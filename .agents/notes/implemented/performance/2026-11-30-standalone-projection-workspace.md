# Decision: Budget the standalone occupied projection by dense workspace

Status: implemented
Date: 2026-11-30

The standalone matrix helpers used a default 4096-AO ceiling on each
metric. That denied asymmetric requests even when their numeric footprint
was much smaller than that of a previously admitted balanced request.
Removing the ceiling without a replacement would leave the Python
compatibility path and the native marshaller without early admission.

Use the installed C++ transport's conservative rate of 256 bytes per
element across the two square metrics and the rectangular cross overlap.
At the former square envelope this is 12 GiB. The caller can change the
byte budget or tighten the separately supplied `ProjectionPolicy` AO cap.
Reject based on shape before FP64 conversion or any eigensolve, including
on the compatibility path. The installed owner still enforces its own
workspace quote; the prepared caller retains its separate staged-state
accounting and passes the remaining budget to standalone compatibility.
Neither the scientific gates nor the transport algorithm changes. The
numeric bound is not a bound on elapsed time or process RSS.

Local qualification used an identity source metric with 4097 AOs, a one-AO
target and the last source unit vector as the cross overlap. The previous
standalone call rejected it; the native shape-only query now reports
4,298,113,792 bytes. Both helpers refuse one byte less. With the exact budget
and the existing Python compatibility owner, the complete occupied endpoint
returns the independent closed-form density of 2. The native large endpoint
did not finish within the 240-second probe; its compensated metric refinement
still performs dense cubic work. Native numerical qualification is limited to
the unchanged sizes of the existing tests. The wide probe is local only.
