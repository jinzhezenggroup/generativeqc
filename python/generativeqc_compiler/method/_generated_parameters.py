"""Generated from method_parameters.json; do not edit by hand."""

import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypedDict

PARAMETER_SOURCE_SHA256 = '15f5c5a0d7a67845946f452b9e0104b1d60ea537b9bd6ed93a3a91625f93f2f6'
D3_TABLE_SHA256 = '9ff932ea598f690c1fb599a67762060ba1907102d5ec132164f2a7e8886cd22e'
D3_RADII_SHA256 = '92b32fada844a337204b84f2d961473bad5737240765eb8d0727a62827de5111'

_SOURCE_PATH = Path(__file__).with_name('method_parameters.json')


def _freeze_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def _freeze_mapping(
    records: list[tuple[str, dict[str, Any]]],
) -> MappingProxyType[str, MappingProxyType[str, Any]]:
    return MappingProxyType(
        {
            name: MappingProxyType({k: _freeze_value(v) for k, v in params.items()})
            for name, params in records
        }
    )


def _load_parameter_tables() -> tuple[
    MappingProxyType[str, MappingProxyType[str, Any]],
    MappingProxyType[str, MappingProxyType[str, Any]],
    MappingProxyType[str, MappingProxyType[str, Any]],
    MappingProxyType[str, MappingProxyType[str, Any]],
    MappingProxyType[str, MappingProxyType[str, Any]],
]:
    raw_bytes = _SOURCE_PATH.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != PARAMETER_SOURCE_SHA256:
        raise ValueError(
            f'method_parameters.json SHA-256 mismatch: expected {PARAMETER_SOURCE_SHA256}, got {actual_sha256}'
        )
    payload = json.loads(raw_bytes.decode('utf-8'))
    identity = payload['d3_data_identity']
    d3_records = [
        (
            record['name'],
            {
                **record['parameters'],
                'table_sha256': identity['table_sha256'],
                'radii_sha256': identity['radii_sha256'],
            },
        )
        for record in payload['d3_bj']
    ]
    d3_zero_records = [
        (
            record['name'],
            {
                **record['parameters'],
                'table_sha256': identity['table_sha256'],
                'radii_sha256': identity['radii_sha256'],
            },
        )
        for record in payload['d3_zero']
    ]
    d4_records = [
        (record['name'], dict(record['parameters']))
        for record in payload['d4']
        if record.get('python_spec')
    ]
    gcp_records = [
        (record['name'], dict(record['parameters']))
        for record in payload['gcp']
    ]
    provenance = [
        (f"{category}:{record['name']}", dict(record.get('provenance', {})))
        for category in ('d3_bj', 'd4', 'gcp', 'd3_zero')
        for record in payload[category]
    ]
    return (
        _freeze_mapping(d3_records),
        _freeze_mapping(d4_records),
        _freeze_mapping(gcp_records),
        _freeze_mapping(d3_zero_records),
        _freeze_mapping(provenance),
    )


(
    D3_BJ_PARAMETER_SETS,
    D4_PARAMETER_SETS,
    GCP_PARAMETER_SETS,
    D3_ZERO_PARAMETER_SETS,
    PARAMETER_PROVENANCE,
) = _load_parameter_tables()

def _parameter_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError('parameter must be a finite real scalar')
    return float(value)

def _parameter_str(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError('parameter must be a nonempty string')
    return value

def _parameter_bool(value: object) -> bool:
    if type(value) is not bool:
        raise TypeError('parameter must be a bool')
    return value

def _parameter_ints(value: object) -> tuple[int, ...]:
    if not isinstance(value, tuple) or not value or any(type(x) is not int for x in value):
        raise TypeError('parameter must be a nonempty integer tuple')
    return tuple(int(x) for x in value)

class D3Parameters(TypedDict):
    s6: float
    s8: float
    a1: float
    a2: float
    s9: float
    table_sha256: str
    radii_sha256: str

def d3_parameters(name: str) -> D3Parameters:
    value = D3_BJ_PARAMETER_SETS[name]
    return {
        's6': _parameter_float(value['s6']),
        's8': _parameter_float(value['s8']),
        'a1': _parameter_float(value['a1']),
        'a2': _parameter_float(value['a2']),
        's9': _parameter_float(value['s9']),
        'table_sha256': _parameter_str(value['table_sha256']),
        'radii_sha256': _parameter_str(value['radii_sha256']),
    }

class D4Parameters(TypedDict):
    s6: float
    s8: float
    s9: float
    a1: float
    a2: float
    ga: float
    gc: float
    profile: str
    reference_model: str
    charge_model: str
    cn_cutoff: float
    pair_cutoff: float
    atm_cutoff: float
    charge_cn_cutoff: float
    table_sha256: str
    charge_parameter_sha256: str

def d4_parameters(name: str) -> D4Parameters:
    value = D4_PARAMETER_SETS[name]
    return {
        's6': _parameter_float(value['s6']),
        's8': _parameter_float(value['s8']),
        's9': _parameter_float(value['s9']),
        'a1': _parameter_float(value['a1']),
        'a2': _parameter_float(value['a2']),
        'ga': _parameter_float(value['ga']),
        'gc': _parameter_float(value['gc']),
        'profile': _parameter_str(value['profile']),
        'reference_model': _parameter_str(value['reference_model']),
        'charge_model': _parameter_str(value['charge_model']),
        'cn_cutoff': _parameter_float(value['cn_cutoff']),
        'pair_cutoff': _parameter_float(value['pair_cutoff']),
        'atm_cutoff': _parameter_float(value['atm_cutoff']),
        'charge_cn_cutoff': _parameter_float(value['charge_cn_cutoff']),
        'table_sha256': _parameter_str(value['table_sha256']),
        'charge_parameter_sha256': _parameter_str(value['charge_parameter_sha256']),
    }

class GCPParameters(TypedDict):
    basis: str
    sigma: float
    eta: float
    eta_spec: float
    alpha: float
    beta: float
    damping_scale: float
    damping_exponent: float
    damping: bool
    parameter_sha256: str
    implementation_sha256: str
    vdw_radii_sha256: str
    data_sha256: str
    source: str
    source_revision: str
    license: str
    profile: str
    supported_atomic_numbers: tuple[int, ...]

def gcp_parameters(name: str) -> GCPParameters:
    value = GCP_PARAMETER_SETS[name]
    return {
        'basis': _parameter_str(value['basis']),
        'sigma': _parameter_float(value['sigma']),
        'eta': _parameter_float(value['eta']),
        'eta_spec': _parameter_float(value['eta_spec']),
        'alpha': _parameter_float(value['alpha']),
        'beta': _parameter_float(value['beta']),
        'damping_scale': _parameter_float(value['damping_scale']),
        'damping_exponent': _parameter_float(value['damping_exponent']),
        'damping': _parameter_bool(value['damping']),
        'parameter_sha256': _parameter_str(value['parameter_sha256']),
        'implementation_sha256': _parameter_str(value['implementation_sha256']),
        'vdw_radii_sha256': _parameter_str(value['vdw_radii_sha256']),
        'data_sha256': _parameter_str(value['data_sha256']),
        'source': _parameter_str(value['source']),
        'source_revision': _parameter_str(value['source_revision']),
        'license': _parameter_str(value['license']),
        'profile': _parameter_str(value['profile']),
        'supported_atomic_numbers': _parameter_ints(value['supported_atomic_numbers']),
    }

class D3ZeroParameters(TypedDict):
    s6: float
    s8: float
    rs6: float
    rs8: float
    alp: float
    s9: float
    table_sha256: str
    radii_sha256: str

def d3_zero_parameters(name: str) -> D3ZeroParameters:
    value = D3_ZERO_PARAMETER_SETS[name]
    return {
        's6': _parameter_float(value['s6']),
        's8': _parameter_float(value['s8']),
        'rs6': _parameter_float(value['rs6']),
        'rs8': _parameter_float(value['rs8']),
        'alp': _parameter_float(value['alp']),
        's9': _parameter_float(value['s9']),
        'table_sha256': _parameter_str(value['table_sha256']),
        'radii_sha256': _parameter_str(value['radii_sha256']),
    }
