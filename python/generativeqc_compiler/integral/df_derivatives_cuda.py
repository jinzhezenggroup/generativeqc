"""Bounded DF Gaussian-moment polynomial lowering with analytic basis response."""

import typing
from itertools import product

from .df_derivatives import build_df_derivative_ir
from .ir_serialization import integral_to_payload


def df_derivative_inventory(
    *,
    auxiliary_g: bool = False,
    auxiliary_h: bool = False,
    scalar_type: str = "double",
    maximum_orbital: int = 3,
) -> typing.Any:
    """Describe one emitted response domain, independent of native tiling.

    Orbital g uses the through-h variant's raised-moment workspace; it is not
    admission of external orbital h or auxiliary i shells.
    """
    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    if auxiliary_g and auxiliary_h:
        raise ValueError("select one auxiliary derivative domain")
    if maximum_orbital not in (3, 4) or (maximum_orbital == 4 and not auxiliary_h):
        raise ValueError("orbital g requires the auxiliary-through-h response domain")
    auxiliary_extent = 6 if auxiliary_h else 5 if auxiliary_g else 4
    inventory = {
        "schema": "generativeqc.df_derivatives",
        "version": 1,
        "precision": "fp64",
        "maximum_boys_order": max(
            2 * (auxiliary_extent - 1),
            2 * maximum_orbital + auxiliary_extent - 1,
        )
        + 1,
        "lowering": "gaussian_moment_polynomials",
        "radial_kernels": {
            "coulomb": {"omega": "zero", "kernel": "1/r"},
            "long_range": {
                "omega": "positive-finite-runtime",
                "kernel": "erf(omega*r)/r",
                "moment_substitution": "t=omega/hypot(omega,sqrt(rho))*u",
                "center_response": "fixed-exponents-and-omega",
            },
        },
        "programs": [
            integral_to_payload(
                build_df_derivative_ir(family, angular, weighted=weighted)
            )
            for family, extents in (
                ("coulomb_metric", (auxiliary_extent,) * 2),
                (
                    "three_center_eri",
                    (maximum_orbital + 1, maximum_orbital + 1, auxiliary_extent),
                ),
            )
            for angular in product(*(range(size) for size in extents))
            for weighted in (False, True)
        ],
    }
    if scalar_type == "float":
        inventory.update(
            precision="mixed-fp32-polynomials",
            arithmetic={
                "geometry": "fp64",
                "boys": "fp64",
                "moment_polynomials": "fp32",
                "moment_convolution": "fp32",
                "primitive_derivative": "fp32",
                "returned_channels": "fp64",
                "contracted_accumulation": "consumer-owned",
            },
        )
    return inventory


def emit_df_geometry_cuda(
    name: typing.Any = "prepare_geometry",
    *,
    moments: typing.Any = "boys_values(total+1,rho*distance,g.f,work);",
    compensated: bool = False,
    range_separated: bool = False,
    range_moments: str | None = None,
) -> typing.Any:
    """Share primitive geometry between polynomial and Rys derivative lowering.

    ``moments`` injects a compiler-owned quadrature call into the same Gaussian
    product/decay preparation. Keep its position before the prefactor identical
    to the existing polynomial path, including floating-point operation order.
    The emitted function lives where Vec3, Geometry, BoysWork and component
    already name the scalar derivative contract; no native equations are copied.
    A custom quadrature must explicitly supply ``range_moments`` to consume
    ``(rho*theta)*distance`` in the scaled integration coordinate. This keeps
    an unadapted custom rule from silently evaluating the Coulomb operator.
    """
    if range_separated and range_moments is None:
        if moments != "boys_values(total+1,rho*distance,g.f,work);":
            raise ValueError(
                "range-separated DF geometry does not support custom moments without a range rule"
            )
        range_moments = "boys_values(total+1,(rho*theta)*distance,g.f,work);"
    if compensated:
        source = r"""__device__ __forceinline__ void prepare_geometry(double alpha,Vec3 A,double beta,Vec3 B,
    double gamma,Vec3 C,unsigned total,Geometry& g,BoysWork* work=nullptr) {
  const double p=alpha+beta,q=gamma;
  const double inv_sum=1.0/(p+q);
  const double rho=p*q*inv_sum;
  g.sx=q*inv_sum;g.sy=p*inv_sum;g.ip=0.5/p;g.iq=0.5/q;
  const double inv_p=2.0*g.ip;
  const double neg_beta_inv_p=-beta*inv_p,alpha_inv_p=alpha*inv_p;
  double distance=0,ab2=0;
  for(unsigned axis=0;axis<3;++axis) {
    const double ab=component(A,axis)-component(B,axis);
    g.pa[axis]=neg_beta_inv_p*ab;g.pb[axis]=alpha_inv_p*ab;
    g.dx[axis]=component(A,axis)-component(C,axis)+g.pa[axis];
    distance+=g.dx[axis]*g.dx[axis];ab2+=ab*ab;
  }
  boys_values(total+1,rho*distance,g.f,work);
  g.prefactor=34.986836655249725694*(inv_p*(2.0*g.iq)*sqrt(inv_sum))*exp(neg_beta_inv_p*alpha*ab2);
}"""
    else:
        source = r"""__device__ __forceinline__ void prepare_geometry(double alpha,Vec3 A,double beta,Vec3 B,
    double gamma,Vec3 C,unsigned total,Geometry& g,BoysWork* work=nullptr) {
  const double p=alpha+beta,q=gamma;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  const double inv_sqrt_sum=rsqrt(p+q);
  const double inv_sum=inv_sqrt_sum*inv_sqrt_sum;
#else
  const double inv_sum=1.0/(p+q);
  const double inv_sqrt_sum=sqrt(inv_sum);
#endif
  const double rho=p*q*inv_sum;
  g.sx=q*inv_sum;g.sy=p*inv_sum;g.ip=0.5/p;g.iq=0.5/q;
  const double inv_p=2.0*g.ip;
  const double neg_beta_inv_p=-beta*inv_p,alpha_inv_p=alpha*inv_p;
  double distance=0,ab2=0;
  for(unsigned axis=0;axis<3;++axis) {
    const double ab=component(A,axis)-component(B,axis);
    g.pa[axis]=neg_beta_inv_p*ab;g.pb[axis]=alpha_inv_p*ab;
    g.dx[axis]=component(A,axis)-component(C,axis)+g.pa[axis];
    distance+=g.dx[axis]*g.dx[axis];ab2+=ab*ab;
  }
  boys_values(total+1,rho*distance,g.f,work);
  g.prefactor=(34.986836655249725694*4.0)*g.ip*g.iq*inv_sqrt_sum*exp(neg_beta_inv_p*alpha*ab2);
}"""
    if range_separated:
        assert range_moments is not None
        source = (
            source.replace(
                "BoysWork* work=nullptr)", "BoysWork* work=nullptr,double omega=0.0)"
            )
            .replace(
                "  boys_values(total+1,rho*distance,g.f,work);",
                """  // t=sqrt(theta)*u maps the erf kernel to the same moment polynomials.
  // Exponents are fixed under center differentiation, including theta.
  double scale=1.0,theta=1.0;
  if(omega>0.0) { scale=omega/hypot(omega,sqrt(rho));theta=scale*scale; }
  g.sx*=theta;g.sy*=theta;
  __DF_RANGE_MOMENTS__""".replace(
                    "__DF_RANGE_MOMENTS__",
                    range_moments,
                ),
            )
            .replace(
                "*exp(neg_beta_inv_p*alpha*ab2);",
                "*exp(neg_beta_inv_p*alpha*ab2)*scale;",
            )
        )
    source = source.replace("prepare_geometry(", name + "(", 1).replace(
        "boys_values(total+1,rho*distance,g.f,work);", moments, 1
    )
    if compensated:
        # The geometry equations and order stay shared. component() in this
        # namespace returns Wide, so coordinate subtraction also retains its
        # residual. The split prefactor is 2*pi**(5/2), rounded only at output.
        source = source.replace("double", "Wide").replace(
            "34.986836655249725694", "Wide(34.986836655249725,7.2256294425378e-16)"
        )
    return source


def emit_df_boys_cuda(*, compensated: bool = False) -> str:
    """Emit the shared FP64 positive-series/downward Boys evaluation.

    Callers own order+1 output slots. Value and derivative consumers use the
    same arithmetic and convergence rule; no fitted high-order Rys rule is
    introduced by the g-auxiliary value consumer.
    """
    if compensated:
        source = r"""/** Diagnostic metadata describes the actual positive-series branch, not FLOPs.
 * A null sink is a compile-time constant in the normal inlined callers.
 * Zero arguments still execute the series; small_argument is a subdomain of
 * that branch, never a claim that a separate asymptotic formula was used.
 */
struct BoysWork {
  unsigned series_iterations{},series{},large_argument{},small_argument{};
};
/** Positive-term series/downward recurrence avoids small-T cancellation. */
__device__ __forceinline__ void boys_values(unsigned order,double argument,double* f,
                                           BoysWork* work=nullptr) {
  if(work) *work={};
  const double decay=exp(-argument);
  if (argument<30.0) {
    if(work) {work->series=1;work->small_argument=argument<1e-8;}
    double term=1.0/(2*order+1),sum=term;
    for(unsigned k=1;k<180;++k) {
      term*=2*argument/(2*order+2*k+1); sum+=term;
      if(work) ++work->series_iterations;
      if(term<1e-17*sum) break;
    }
    f[order]=decay*sum;
    for(unsigned n=order;n>0;--n) f[n-1]=(2*argument*f[n]+decay)/(2*n-1);
  } else {
    if(work) work->large_argument=1;
    const double sqrt_arg=sqrt(argument);
    f[0]=0.88622692545275801365*erf(sqrt_arg)/sqrt_arg;
    const double inv_two_arg=0.5/argument;
    for(unsigned n=1;n<=order;++n) f[n]=((2*n-1)*f[n-1]-decay)*inv_two_arg;
  }
}
"""
        source = (
            source.replace("double", "Wide")
            .replace("1.0/(2*order+1)", "Wide(1)/(2*order+1)")
            .replace("1e-17*sum", "1e-30*sum")
            .replace(
                "0.88622692545275801365",
                "Wide(0.886226925452758,-3.8332932499128993e-17)",
            )
        )
        return source
    inv_odd_rows = ",\n".join(
        "  "
        + ", ".join(repr(1.0 / (2 * i + 1)) for i in range(start, min(start + 4, 200)))
        for start in range(0, 200, 4)
    )
    return (
        f"""/** Precomputed reciprocals 1 / (2*m + 1) for division-free Boys recurrence. */
__device__ const double kDfBoysInvOdd[200] = {{
{inv_odd_rows}
}};
__device__ __forceinline__ double df_boys_inv_odd(unsigned idx) {{
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  return idx < 200U ? __ldg(kDfBoysInvOdd + idx) : 1.0 / (2 * idx + 1);
#else
  return idx < 200U ? kDfBoysInvOdd[idx] : 1.0 / (2 * idx + 1);
#endif
}}
"""
        + r"""/** Diagnostic metadata describes the actual positive-series branch, not FLOPs.
 * A null sink is a compile-time constant in the normal inlined callers.
 * Zero arguments still execute the series; small_argument is a subdomain of
 * that branch, never a claim that a separate asymptotic formula was used.
 */
struct BoysWork {
  unsigned series_iterations{},series{},large_argument{},small_argument{};
};
/** Positive-term series/downward recurrence avoids small-T cancellation. */
__device__ __forceinline__ void boys_values(unsigned order,double argument,double* f,
                                           BoysWork* work=nullptr) {
  if(work) *work={};
  const double decay=exp(-argument);
  const double two_arg=2.0*argument;
  if (argument<30.0) {
    if(work) {work->series=1;work->small_argument=argument<1e-8;}
    double term=df_boys_inv_odd(order),sum=term;
    for(unsigned k=1;k<180;++k) {
      term*=two_arg*df_boys_inv_odd(order+k); sum+=term;
      if(work) ++work->series_iterations;
      if(term<1e-17*sum) break;
    }
    f[order]=decay*sum;
    for(unsigned n=order;n>0;--n) f[n-1]=(two_arg*f[n]+decay)*df_boys_inv_odd(n-1);
  } else {
    if(work) work->large_argument=1;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    const double inv_sqrt=rsqrt(argument);
    const double erf_val=isfinite(argument)?erf(argument*inv_sqrt):1.0;
    const double inv_two_arg=0.5*(inv_sqrt*inv_sqrt);
#else
    const double sqrt_arg=sqrt(argument);
    const double inv_sqrt=1.0/sqrt_arg;
    const double erf_val=erf(sqrt_arg);
    const double inv_two_arg=0.5/argument;
#endif
    f[0]=0.88622692545275801365*erf_val*inv_sqrt;
    for(unsigned n=1;n<=order;++n) f[n]=((2*n-1)*f[n-1]-decay)*inv_two_arg;
  }
}
"""
    )


def emit_df_polynomial_dot_cuda(*, scalar_type: str = "double", slots: int = 20) -> str:
    """Emit an O(D^2) two-stage factored 3D polynomial-Boys contraction.

    Replaces the O(D^3) triple loop ``sum_{i,j,k} a[i] b[j] c[k] f[i+j+k]``
    with ``ab = convolve(a, b)`` followed by ``sum_{m,k} ab[m] c[k] f[m+k]``,
    with O(D) fast paths whenever any Cartesian axis has degree zero.
    """
    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    zero = "0.0f" if scalar_type == "float" else "0.0"
    return f"""/** Integrate the product of three polynomials using exact Boys moments in O(D^2). */
__device__ {scalar_type} dot(unsigned da,const {scalar_type}* a,unsigned db,const {scalar_type}* b,
    unsigned dc,const {scalar_type}* c,const {scalar_type}* f) {{
  {scalar_type} ab[{slots}];
  const unsigned dab=da+db;
  if(da==0U) {{
    const {scalar_type} a0=a[0];
    for(unsigned j=0U;j<=db;++j) ab[j]=a0*b[j];
  }} else if(db==0U) {{
    const {scalar_type} b0=b[0];
    for(unsigned i=0U;i<=da;++i) ab[i]=a[i]*b0;
  }} else {{
    for(unsigned m=0U;m<=dab;++m) ab[m]={zero};
    for(unsigned i=0U;i<=da;++i) {{
      const {scalar_type} ai=a[i];
      for(unsigned j=0U;j<=db;++j) ab[i+j]+=ai*b[j];
    }}
  }}
  {scalar_type} value={zero};
  if(dc==0U) {{
    for(unsigned m=0U;m<=dab;++m) value+=ab[m]*f[m];
    return c[0]*value;
  }}
  for(unsigned m=0U;m<=dab;++m) {{
    {scalar_type} inner={zero};
    const {scalar_type}* f_row=f+m;
    for(unsigned k=0U;k<=dc;++k) inner+=c[k]*f_row[k];
    value+=ab[m]*inner;
  }}
  return value;
}}
"""


def _emit_df_derivative_axis_polynomial_1d(
    *,
    slots: int,
    max_bra_degree: int,
    auxiliary_maximum: int,
    maximum_orbital: int,
    scalar_type: str,
) -> str:
    """Emit an O(L^2) 1D Hermite-shift-polynomial evaluator for DF derivatives.

    Replaces the multi-megabyte symbolic ``switch`` tables (up to 16 MB for
    CABS-i) with exact 1D McMurchie--Davidson bra/ket Hermite recurrences
    (closed-form zero-shift ket through c=6 with ``(-1)^u`` parity absorbed)
    and a rolling two-buffer shift-polynomial accumulation in ``scalar_type``.
    """
    t = scalar_type
    zero = "0.0f" if t == "float" else "0.0"
    one = "1.0f" if t == "float" else "1.0"
    lit = (lambda x: f"{x}.0f") if t == "float" else (lambda x: f"{x}.0")
    a_bound = auxiliary_maximum + 2
    b_bound = maximum_orbital + 2
    c_bound = auxiliary_maximum + 1
    return f"""/** Exact coefficients in u=t^2 via O(L^2) 1D Hermite-shift-polynomial recurrence. */
__device__ __noinline__ void axis_polynomial(unsigned a,unsigned b,unsigned c,
    {t} pa,{t} pb,{t} dx,{t} sx,{t} sy,{t} ip,{t} iq,{t}* out) {{
  (void)sy;
  if(a>={a_bound}U || b>={b_bound}U || c>={c_bound}U ||
     (a=={maximum_orbital + 1}U && b=={maximum_orbital + 1}U) ||
     (a>{maximum_orbital + 1}U && b!=0U)) {{
    out[0]=NAN;
    return;
  }}
  if(a==0U && b==0U && c==0U) {{
    out[0]={one};
    return;
  }}
  // 1. Bra 1D McMurchie--Davidson Hermite row E_bra[0..a+b].
  // Keep both ping-pong buffers in outer scope so e_cur stays valid for odd ab >= 3.
  {t} eb0[{max_bra_degree + 1}];
  {t} eb1[{max_bra_degree + 1}];
  {t}* e_cur=eb0;
  const unsigned ab=a+b;
  if(ab==0U) {{
    eb0[0]={one};
  }} else if(ab==1U) {{
    eb0[0]=a==1U ? pa : pb;
    eb0[1]=ip;
  }} else if(ab==2U) {{
    const {t} s0=a>=1U ? pa : pb;
    const {t} s1=b>=1U ? pb : pa;
    eb0[0]=s0*s1+ip;
    eb0[1]=(s0+s1)*ip;
    eb0[2]=ip*ip;
  }} else {{
    {t}* e_nxt=eb1;
    e_cur[0]={one};
    unsigned cur_deg=0U;
    for(unsigned step=0U;step<a;++step) {{
      const unsigned nxt_deg=cur_deg+1U;
      for(unsigned k=0U;k<=nxt_deg;++k) {{
        {t} v=k<=cur_deg ? pa*e_cur[k] : {zero};
        if(k>0U) v+=ip*e_cur[k-1U];
        if(k+1U<=cur_deg) v+=static_cast<{t}>(k+1U)*e_cur[k+1U];
        e_nxt[k]=v;
      }}
      {t}* tmp=e_cur;e_cur=e_nxt;e_nxt=tmp;
      cur_deg=nxt_deg;
    }}
    for(unsigned step=0U;step<b;++step) {{
      const unsigned nxt_deg=cur_deg+1U;
      for(unsigned k=0U;k<=nxt_deg;++k) {{
        {t} v=k<=cur_deg ? pb*e_cur[k] : {zero};
        if(k>0U) v+=ip*e_cur[k-1U];
        if(k+1U<=cur_deg) v+=static_cast<{t}>(k+1U)*e_cur[k+1U];
        e_nxt[k]=v;
      }}
      {t}* tmp=e_cur;e_cur=e_nxt;e_nxt=tmp;
      cur_deg=nxt_deg;
    }}
  }}

  // 2. Convolve with closed-form zero-shift ket Hermite E_ket(c; 0, iq)
  //    with (-1)^u parity absorbed: h[m] = sum_{{k+u=m}} (-1)^u E_bra[k] E_ket[u].
  const unsigned deg=ab+c;
  {t} h[{slots}];
  for(unsigned m=0U;m<=deg;++m) h[m]={zero};
  switch(c) {{
    case 0U:
      for(unsigned k=0U;k<=ab;++k) h[k]=e_cur[k];
      break;
    case 1U: {{
      const {t} k1=-iq;
      for(unsigned k=0U;k<=ab;++k) h[k+1U]=k1*e_cur[k];
      break;
    }}
    case 2U: {{
      const {t} k0=iq,k2=iq*iq;
      for(unsigned k=0U;k<=ab;++k) {{
        const {t} ek=e_cur[k];
        h[k]+=k0*ek;
        h[k+2U]+=k2*ek;
      }}
      break;
    }}
    case 3U: {{
      const {t} iq2=iq*iq,k1=-{lit(3)}*iq2,k3=-iq2*iq;
      for(unsigned k=0U;k<=ab;++k) {{
        const {t} ek=e_cur[k];
        h[k+1U]+=k1*ek;
        h[k+3U]+=k3*ek;
      }}
      break;
    }}
    case 4U: {{
      const {t} iq2=iq*iq,iq3=iq2*iq,k0={lit(3)}*iq2,k2={lit(6)}*iq3,k4=iq2*iq2;
      for(unsigned k=0U;k<=ab;++k) {{
        const {t} ek=e_cur[k];
        h[k]+=k0*ek;
        h[k+2U]+=k2*ek;
        h[k+4U]+=k4*ek;
      }}
      break;
    }}
    case 5U: {{
      const {t} iq2=iq*iq,iq3=iq2*iq,iq4=iq2*iq2;
      const {t} k1=-{lit(15)}*iq3,k3=-{lit(10)}*iq4,k5=-iq4*iq;
      for(unsigned k=0U;k<=ab;++k) {{
        const {t} ek=e_cur[k];
        h[k+1U]+=k1*ek;
        h[k+3U]+=k3*ek;
        h[k+5U]+=k5*ek;
      }}
      break;
    }}
    case 6U: {{
      const {t} iq2=iq*iq,iq3=iq2*iq,iq4=iq2*iq2,iq5=iq4*iq;
      const {t} k0={lit(15)}*iq3,k2={lit(45)}*iq4,k4={lit(15)}*iq5,k6=iq3*iq3;
      for(unsigned k=0U;k<=ab;++k) {{
        const {t} ek=e_cur[k];
        h[k]+=k0*ek;
        h[k+2U]+=k2*ek;
        h[k+4U]+=k4*ek;
        h[k+6U]+=k6*ek;
      }}
      break;
    }}
    default: {{
      {t} ek0[{c_bound}]{{}};
      {t} ek1[{c_bound}]{{}};
      {t}* k_cur=ek0;
      {t}* k_nxt=ek1;
      k_cur[0]={one};
      for(unsigned step=0U;step<c;++step) {{
        const unsigned nxt=step+1U;
        for(unsigned u=0U;u<=nxt;++u) {{
          {t} v=u>0U ? iq*k_cur[u-1U] : {zero};
          if(u+1U<=step) v+=static_cast<{t}>(u+1U)*k_cur[u+1U];
          k_nxt[u]=v;
        }}
        {t}* tmp=k_cur;k_cur=k_nxt;k_nxt=tmp;
      }}
      for(unsigned u=(c&1U);u<=c;u+=2U) {{
        const {t} ku=(u&1U) ? -k_cur[u] : k_cur[u];
        for(unsigned k=0U;k<=ab;++k) h[k+u]+=ku*e_cur[k];
      }}
      break;
    }}
  }}

  // 3. Accumulate out[n] = sum_m h[m] * S_m(dx, rho_eff; u) in O(deg^2) via
  //    two rolling 1D buffers updated in descending n order.
  for(unsigned n=0U;n<=deg;++n) out[n]={zero};
  out[0]=h[0];
  if(deg==0U) return;
  // Since ip = 1/(2*p) and sx = theta*q/(p+q), -2*rho*theta = -sx/ip for full,
  // long-range (erf), and fitted Slater geminal kernels alike.
  const {t} c2=-sx/ip;
  const {t} c1=c2*dx;
  out[1]+=h[1]*c1;
  if(deg==1U) return;
  if(deg==2U) {{
    const {t} h2=h[2];
    out[1]+=h2*c2;
    out[2]+=h2*(c1*c1);
    return;
  }}
  {t} sb0[{slots}]{{}};
  {t} sb1[{slots}]{{}};
  {t}* s0=sb0;
  {t}* s1=sb1;
  s0[0]={one};
  s1[1]=c1;
  for(unsigned m=2U;m<=deg;++m) {{
    const {t} cm=c2*static_cast<{t}>(m-1U);
    const {t} hm=h[m];
    const unsigned lo=(m+1U)>>1;
    for(unsigned n=m;n>=lo;--n) {{
      const {t} val=c1*s1[n-1U]+cm*s0[n-1U];
      s0[n]=val;
      out[n]+=hm*val;
    }}
    s0[lo-1U]={zero};
    {t}* tmp=s0;s0=s1;s1=tmp;
  }}
}}
"""


def emit_df_derivatives_cuda(
    *,
    auxiliary_g: bool = False,
    auxiliary_h: bool = False,
    scalar_type: str = "double",
    maximum_orbital: int = 3,
    fitted_geminal: bool = False,
    cabs_h: bool = False,
    cabs_i: bool = False,
) -> str:
    """Share base axis moments and Boys values across all independent centers.

    The derivative of an unnormalized basis factor is
    2*alpha*g_(a+1) - a*g_(a-1). This is applied to the same moment DAG as the
    value generator, at generation time. A branch owns at most eleven scalar
    coefficients; the runtime holds bounded coefficient arrays, never AD state.
    The explicit auxiliary-g variant shares this algebra but owns twelve slots,
    F_11 and role-checked internal raising. It is emitted into a separate
    namespace; requesting it does not promote any public force capability.
    The separately selected h variant owns thirteen slots and F12. Both share
    the same moment DAG and analytic single-center Gaussian derivative rule.
    Selecting ``maximum_orbital=4`` with the h variant owns fifteen slots/F14,
    including either raised orbital center without admitting public orbital h.

    The separate molecular CABS h selection admits two combined-basis h slots
    and a fitting shell through h (F16 for the highest single raise). The
    opt-in i/i/i molecular domain uses F19. Both keep the same Gaussian
    recurrence and physical center recovery; conventional DF source inventories
    keep their original orbital domains.

    Positive omega selects the same radial kernel in the metric and the
    three-center response. Zero preserves Coulomb. Long-range production uses
    only the FP64 policy; other emitted candidates need separate qualification.

    Fitted Slater operators (``fitted_geminal=True``) replace the ordinary Boys
    vector with the analytic moments of the selected geminal in FP64. The shell
    bounds, value/derivative polynomials and physical translation relation
    remain shared.

    The optional float candidate narrows polynomial inputs, DAG temporaries,
    moment products and derivative sums, not just the output storage. Gaussian
    geometry and Boys preparation retain FP64 before an explicit narrowing
    boundary. Returned channels widen once into the existing response ABI.
    This compiler candidate alone does not admit a production force path; its
    consumer must own qualification and pre-scatter strict recovery.
    """
    if fitted_geminal and scalar_type != "double":
        raise ValueError("fitted-geminal nuclear response requires FP64")
    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    if cabs_i:
        if (
            maximum_orbital != 6
            or auxiliary_h
            or auxiliary_g
            or cabs_h
            or scalar_type != "double"
        ):
            raise ValueError(
                "CABS i sources require FP64 and the explicit i/i/i response domain"
            )
    elif cabs_h:
        if maximum_orbital != 5 or not auxiliary_h or scalar_type != "double":
            raise ValueError(
                "CABS h sources require FP64 and the h/h/h response domain"
            )
    elif maximum_orbital not in (3, 4) or (maximum_orbital == 4 and not auxiliary_h):
        raise ValueError("orbital g requires the auxiliary-through-h response domain")
    prefix = r"""// Generated DF metric/three-center first derivatives.
#ifndef GENERATIVEQC_GENERATED_DF_DERIVATIVES_CUH
#define GENERATIVEQC_GENERATED_DF_DERIVATIVES_CUH
#include <cuda_runtime.h>
#include <cmath>
namespace generativeqc::scf::generated_df_derivatives {
struct Vec3 { double x,y,z; };
struct Angular { unsigned x,y,z; };
struct Response { double value; Vec3 first,second,third; };
__device__ __forceinline__ unsigned order(Angular a) { return a.x+a.y+a.z; }
__device__ __forceinline__ double component(Vec3 a,unsigned i) { return i==0?a.x:i==1?a.y:a.z; }
__device__ __forceinline__ unsigned power(Angular a,unsigned i) { return i==0?a.x:i==1?a.y:a.z; }
__DF_BOYS__"""
    if auxiliary_g and auxiliary_h:
        raise ValueError("select one auxiliary derivative domain")
    auxiliary_maximum = 6 if cabs_i else 5 if auxiliary_h else 4 if auxiliary_g else 3
    slots = max(2 * maximum_orbital + auxiliary_maximum + 2, 2 * auxiliary_maximum + 2)
    max_bra_degree = max(2 * maximum_orbital + 1, auxiliary_maximum + 1)
    lines = [
        prefix.replace("__DF_BOYS__", "" if fitted_geminal else emit_df_boys_cuda()),
        _emit_df_derivative_axis_polynomial_1d(
            slots=slots,
            max_bra_degree=max_bra_degree,
            auxiliary_maximum=auxiliary_maximum,
            maximum_orbital=maximum_orbital,
            scalar_type=scalar_type,
        ),
        r"""
__DF_POLYNOMIAL_DOT__/** One primitive product, independent of the AO components using it. */
struct Geometry {
  double pa[3],pb[3],dx[3],sx,sy,ip,iq,prefactor,f[11];
};
__DF_GEOMETRY_PREPARATION__
__device__ __noinline__ Response evaluate(bool metric,double alpha,Vec3 A,Angular a,
    double beta,Vec3 B,Angular b,double gamma,Vec3 C,Angular c,double omega=0.0,bool responses=true) {
  const double invalid=NAN;
  if (order(a)>3 || order(b)>3 || order(c)>3 || !(alpha>0) || !(gamma>0) ||
      (!metric && !(beta>0))) return {invalid,{invalid,invalid,invalid},{invalid,invalid,invalid},{invalid,invalid,invalid}};
__DF_EVALUATE_GEOMETRY__
  const auto& pa=geometry.pa;const auto& pb=geometry.pb;const auto& dx=geometry.dx;
  __DF_MOMENT_INPUTS__
  const __DF_ARITHMETIC__ sx=geometry.sx,sy=geometry.sy,ip=geometry.ip,iq=geometry.iq;
  const __DF_ARITHMETIC__ prefactor=geometry.prefactor;
  __DF_ARITHMETIC__ base[3][11];
  unsigned degree[3];
  for(unsigned axis=0;axis<3;++axis) {
    const unsigned na=power(a,axis),nb=power(b,axis),nc=power(c,axis);
    degree[axis]=na+nb+nc;
    if(degree[axis]==0U) {
      base[axis][0]=__DF_ONE__;
    } else {
      axis_polynomial(na,nb,nc,pa[axis],pb[axis],dx[axis],sx,sy,ip,iq,base[axis]);
    }
  }
  Response result{};
  if(!responses) {
    result.value=prefactor*dot(degree[0],base[0],degree[1],base[1],degree[2],base[2],f);
    return result;
  }
  __DF_ARITHMETIC__ first[3]{},second[3]{};
  for(unsigned axis=0;axis<3;++axis) {
    const unsigned other=(axis+1)%3,last=(axis+2)%3;
    const unsigned na=power(a,axis),nb=power(b,axis),nc=power(c,axis),d=degree[axis];
    const unsigned d_other=degree[other],d_last=degree[last],d_pair=d_other+d_last;
    __DF_ARITHMETIC__ raised[11],lowered[11],pair_poly[11],axis_weights[11];
    // Pre-convolve base[other] * base[last] and pre-contract with f once per
    // axis so value (on axis 0) and both center derivatives reduce to 1D dots.
    if(d_other==0U) {
      const __DF_ARITHMETIC__ b0=base[other][0];
      for(unsigned j=0U;j<=d_last;++j) pair_poly[j]=b0*base[last][j];
    } else if(d_last==0U) {
      const __DF_ARITHMETIC__ b0=base[last][0];
      for(unsigned i=0U;i<=d_other;++i) pair_poly[i]=base[other][i]*b0;
    } else {
      for(unsigned s=0;s<=d_pair;++s) pair_poly[s]=__DF_ZERO__;
      for(unsigned i=0;i<=d_other;++i) {
        const __DF_ARITHMETIC__ bi=base[other][i];
        for(unsigned j=0;j<=d_last;++j) pair_poly[i+j]+=bi*base[last][j];
      }
    }
    for(unsigned m=0;m<=d+1;++m) {
      const __DF_ARITHMETIC__* f_row=f+m;
      __DF_ARITHMETIC__ acc=__DF_ZERO__;
      for(unsigned s=0;s<=d_pair;++s) acc+=pair_poly[s]*f_row[s];
      axis_weights[m]=acc;
    }
    if(axis==0) {
      __DF_ARITHMETIC__ val_sum=__DF_ZERO__;
      for(unsigned m=0;m<=d;++m) val_sum+=base[0][m]*axis_weights[m];
      result.value=prefactor*val_sum;
    }
    for(unsigned center=0;center<(metric?1U:2U);++center) {
      const unsigned n=center==0?na:nb;
      axis_polynomial(na+(center==0),nb+(center==1),nc,pa[axis],pb[axis],dx[axis],sx,sy,ip,iq,raised);
      if(n) {
        if(d==1U) {
          lowered[0]=__DF_ONE__;
        } else {
          axis_polynomial(na-(center==0),nb-(center==1),nc,pa[axis],pb[axis],dx[axis],sx,sy,ip,iq,lowered);
        }
      }
      // Fuse the analytically differentiated Gaussian factor before integrating
      // the remaining axes; exponents and supplied response weights stay fixed.
      __DF_ARITHMETIC__ resp_sum=__DF_ZERO__;
      for(unsigned i=0;i<=d+1;++i) {
        const __DF_ARITHMETIC__ coeff=2*(center==0?__DF_ALPHA__:__DF_BETA__)*raised[i]-(n && i<d ? n*lowered[i] : __DF_ZERO__);
        resp_sum+=coeff*axis_weights[i];
      }
      const __DF_ARITHMETIC__ response=prefactor*resp_sum;
      if(center==0) first[axis]=response; else second[axis]=response;
    }
  }
  result.first={first[0],first[1],first[2]};
  result.second={second[0],second[1],second[2]};
  result.third={-first[0]-second[0],-first[1]-second[1],-first[2]-second[2]};
  return result;
}
/** A metric has two real auxiliary centers; the internal absent B has no basis normalization. */
__device__ __forceinline__ Response metric(double alpha,Vec3 A,Angular a,double gamma,Vec3 C,Angular c,double omega=0.0) {
  return evaluate(true,alpha,A,a,0.0,A,{0,0,0},gamma,C,c,omega);
}
__device__ __forceinline__ Response three_center(double alpha,Vec3 A,Angular a,
    double beta,Vec3 B,Angular b,double gamma,Vec3 C,Angular c,double omega=0.0) {
  return evaluate(false,alpha,A,a,beta,B,b,gamma,C,c,omega);
}
} // namespace generativeqc::scf::generated_df_derivatives
#endif
""",
    ]
    # The optional fitted Slater source has its own radial moments and namespace.
    # Both operators share the exact same Gaussian angular polynomials and
    # center-derivative rules.
    default_preparation = (
        "  Geometry geometry;\n"
        "  prepare_geometry(alpha,A,beta,B,gamma,C,order(a)+order(b)+order(c),geometry,nullptr,omega);"
    )
    radial_header = ""
    radial_parameters = "double omega=0.0"
    radial_arguments = "omega"
    if fitted_geminal:
        radial_header = '#include "integrals/f12_geminal.hpp"\n'
        parameters = "integrals::GeminalProduct op,const integrals::FittedSlater& fit"
        radial_parameters, radial_arguments = parameters, "op,fit"
        # Reserve one radial moment for the single internal center raise.
        max_order = auxiliary_maximum + 2 * maximum_orbital + 1
        geometry_source = (
            emit_df_geometry_cuda(
                moments=(
                    f"if (!integrals::fitted_geminal_moments<{max_order}>"
                    "(total+1,rho*distance,rho,op,fit,fit,g.f)) return false;"
                )
            )
            .replace("void prepare_geometry(", "bool prepare_geometry(")
            .replace("BoysWork* work=nullptr", parameters)
            .removesuffix("}")
            + "  return true;\n}"
        )
        default_preparation = (
            "  Geometry geometry;\n"
            "  if (!prepare_geometry(alpha,A,beta,B,gamma,C,order(a)+order(b)+order(c),geometry,op,fit))\n"
            "    return {invalid,{invalid,invalid,invalid},{invalid,invalid,invalid},{invalid,invalid,invalid}};"
        )
    else:
        geometry_source = emit_df_geometry_cuda(range_separated=True)
    # Raw and weighted consumers compile this same definition in separate TUs.
    # Device functions need internal linkage, including their NVCC host stubs.
    source = (
        "\n".join(lines)
        .replace(
            "__DF_POLYNOMIAL_DOT__",
            emit_df_polynomial_dot_cuda(scalar_type=scalar_type, slots=slots),
        )
        .replace("__DF_ARITHMETIC__", scalar_type)
        .replace("__DF_ZERO__", "0.0f" if scalar_type == "float" else "0.0")
        .replace("__DF_ONE__", "1.0f" if scalar_type == "float" else "1.0")
        .replace(
            "__DF_MOMENT_INPUTS__",
            "float f[11];\n  for(unsigned index=0;index<=order(a)+order(b)+order(c)+1;++index)\n"
            "    f[index]=static_cast<float>(geometry.f[index]);\n"
            "  const float primitive_alpha=alpha,primitive_beta=beta;"
            if scalar_type == "float"
            else "const auto& f=geometry.f;",
        )
        .replace(
            "__DF_ALPHA__", "primitive_alpha" if scalar_type == "float" else "alpha"
        )
        .replace("__DF_BETA__", "primitive_beta" if scalar_type == "float" else "beta")
        .replace("#include <cmath>\n", "#include <cmath>\n" + radial_header, 1)
        .replace("double omega=0.0", radial_parameters)
        .replace("gamma,C,c,omega);", "gamma,C,c," + radial_arguments + ");")
        .replace("__DF_EVALUATE_GEOMETRY__", default_preparation)
        .replace("__DF_GEOMETRY_PREPARATION__", geometry_source)
        .replace("__device__", "static __device__")
    )
    if auxiliary_g:
        source = (
            source.replace(
                "GENERATIVEQC_GENERATED_DF_DERIVATIVES",
                "GENERATIVEQC_GENERATED_DF_AUXILIARY_G_DERIVATIVES",
            )
            .replace("generated_df_derivatives", "generated_df_auxiliary_g_derivatives")
            # Resize declarations only: out[11] is a real coefficient,
            # not a storage bound, in the newly admitted F_11 branches.
            .replace("f[11]", "f[12]")
            .replace("base[3][11]", "base[3][12]")
            .replace(
                "raised[11],lowered[11],pair_poly[11],axis_weights[11]",
                "raised[12],lowered[12],pair_poly[12],axis_weights[12]",
            )
            .replace(
                "order(a)>3 || order(b)>3 || order(c)>3",
                "order(a)>(metric?4U:3U) || order(b)>3 || order(c)>4",
            )
        )
    if auxiliary_h or cabs_i:
        shell = "i" if cabs_i else "h"
        source = (
            source.replace(
                "GENERATIVEQC_GENERATED_DF_DERIVATIVES",
                f"GENERATIVEQC_GENERATED_DF_AUXILIARY_{shell.upper()}_DERIVATIVES",
            )
            .replace(
                "generated_df_derivatives",
                f"generated_df_auxiliary_{shell}_derivatives",
            )
            .replace("f[11]", f"f[{slots}]")
            .replace("base[3][11]", f"base[3][{slots}]")
            .replace(
                "raised[11],lowered[11],pair_poly[11],axis_weights[11]",
                f"raised[{slots}],lowered[{slots}],pair_poly[{slots}],axis_weights[{slots}]",
            )
            .replace(
                "order(a)>3 || order(b)>3 || order(c)>3",
                f"order(a)>(metric?{auxiliary_maximum}U:{maximum_orbital}U) || "
                f"order(b)>{maximum_orbital} || order(c)>{auxiliary_maximum}",
            )
        )
    if scalar_type == "float":
        source = source.replace(
            "GENERATIVEQC_GENERATED_DF_", "GENERATIVEQC_GENERATED_DF_FP32_"
        ).replace("generated_df_", "generated_df_fp32_")
    if fitted_geminal:
        source = source.replace(
            "GENERATIVEQC_GENERATED_DF_", "GENERATIVEQC_GENERATED_F12_DF_"
        ).replace("generated_df_", "generated_f12_df_")
    return source


def emit_df_derivatives_cpu(
    *,
    auxiliary_g: bool = False,
    auxiliary_h: bool = False,
    scalar_type: str = "double",
    maximum_orbital: int = 3,
    fitted_geminal: bool = False,
    cabs_h: bool = False,
    cabs_i: bool = False,
) -> str:
    """Lower the same generated DF derivative algebra to ordinary host C++.

    Keep one scientific expression source for CUDA and CPU.  The CUDA emitter
    already contains only scalar math after code generation; this adapter removes
    device-only qualifiers/includes without changing any generated arithmetic.
    """

    source = emit_df_derivatives_cuda(
        auxiliary_g=auxiliary_g,
        auxiliary_h=auxiliary_h,
        scalar_type=scalar_type,
        maximum_orbital=maximum_orbital,
        fitted_geminal=fitted_geminal,
        cabs_h=cabs_h,
        cabs_i=cabs_i,
    )
    if cabs_i:
        source = source.replace(
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_I_DERIVATIVES_CUH",
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_I_DERIVATIVES_CPU_HPP",
        )
    if auxiliary_h:
        source = source.replace(
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_H_DERIVATIVES_CUH",
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_H_DERIVATIVES_CPU_HPP",
        )
    if auxiliary_g:
        source = source.replace(
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_G_DERIVATIVES_CUH",
            "GENERATIVEQC_GENERATED_DF_AUXILIARY_G_DERIVATIVES_CPU_HPP",
        )
    source = source.replace(
        "GENERATIVEQC_GENERATED_DF_DERIVATIVES_CUH",
        "GENERATIVEQC_GENERATED_DF_DERIVATIVES_CPU_HPP",
    )
    source = source.replace(
        "GENERATIVEQC_GENERATED_DF_FP32_DERIVATIVES_CUH",
        "GENERATIVEQC_GENERATED_DF_FP32_DERIVATIVES_CPU_HPP",
    ).replace(
        "GENERATIVEQC_GENERATED_DF_FP32_AUXILIARY_G_DERIVATIVES_CUH",
        "GENERATIVEQC_GENERATED_DF_FP32_AUXILIARY_G_DERIVATIVES_CPU_HPP",
    )
    source = source.replace("#include <cuda_runtime.h>\n", "")
    source = source.replace("static __device__ __forceinline__", "inline")
    source = source.replace("static __device__ __noinline__", "inline")
    source = source.replace("static __device__", "inline")
    source = source.replace("__forceinline__", "inline")
    source = source.replace("__noinline__", "")
    if fitted_geminal:
        source = source.replace("_DERIVATIVES_CUH", "_DERIVATIVES_CPU_HPP")
    return source
