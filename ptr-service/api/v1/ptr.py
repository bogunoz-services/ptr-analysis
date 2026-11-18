import numpy as np
from fastapi import APIRouter

from api.schemas.ptr.ptr_fitting_request import PtrFittingRequest
from api.schemas.ptr.ptr_fitting_response import PtrFittingResponse
from api.utils.formaters import format_for_echarts
from domain.models.ptr_parameters import PtrStartingParameters
from infrastructure.service.ptr_processors_builder import PtrProcessorBuilder
from joblib._multiprocessing_helpers import mp

router = APIRouter(prefix="/api/v1/ptr", tags=["ptr"])

@router.post("/ptr-fitting", response_model=PtrFittingResponse)
async def ptr_fitting(
    payload: PtrFittingRequest,
):
    config = PtrStartingParameters(
        l1=payload.l1,
        k1=payload.k1,
        alfa1=payload.alfa1,
        l2=payload.l2,
        rhoc2=payload.rhoc2,
        alfa3=payload.alfa3,
        k3=payload.k3,
        d_pump=payload.d_pump,
        Q=payload.Q,
        anisotropy=payload.anisotropy,
        r21=payload.r21,
        phase_weight=payload.weight,
    )

    mp.set_start_method('spawn', force=True)

    result = (PtrProcessorBuilder()
              .load_dat_data(file_source=payload.file)
              .load_config(config)
              .set_starting_point_count(payload.n_start)
              .build()
              .process())

    freq = result.frequency_hz
    freq_log = np.log10(freq)

    norm_amplitude_data = [
        format_for_echarts(freq_log, result.model_amp),
        format_for_echarts(freq_log, result.model_amp),
    ]

    phase_data = [
        format_for_echarts(freq_log, result.model_phase_deg),
        format_for_echarts(freq_log, result.exp_phase_deg),
    ]

    return PtrFittingResponse(
        norm_amplitude_data=norm_amplitude_data,
        phase_data=phase_data,
        results={
            "anisotropy": result.anisotropy,
            "k2": float(result.k2),
            "alfa2": float(result.alfa2),
            "r32": float(result.r32),
            "kParallel": float(result.k_parallel),
            "r2Amp": float(result.r2_amp),
            "r2Phase": float(result.r2_phase),
            "res_norm": float(result.res_norm),
        }
    )