import hashlib

from fastapi import Header, HTTPException, APIRouter

from api.schemas.ptr.platform_fitting_payload import PlatformFittingPayload, CurvePair
from api.schemas.ptr.ptr_fitting_request import PtrFittingRequest
from api.schemas.ptr.ptr_fitting_response import PtrFittingResponse, PtrFittingResults
from api.utils.formaters import format_for_echarts
from domain.models.service.ptr_parameters import PtrConfiguration
from infrastructure.clients.platform_client import save_fitting, PlatformUnavailable
from infrastructure.service.ptr_processors_builder import PtrProcessorBuilder
from joblib._multiprocessing_helpers import mp

router = APIRouter(prefix="/api/v1/ptr", tags=["ptr"])

def compute_hash(payload: PtrFittingRequest) -> str:
    # deterministycznie z całego wejścia (plik + parametry + n_start)
    return hashlib.sha256(payload.model_dump_json().encode()).hexdigest()

@router.post("/ptr-fitting", response_model=PtrFittingResponse)
async def ptr_fitting(
    payload: PtrFittingRequest,
    authorization: str = Header(...),
):
    config = PtrConfiguration(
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

    freq = result.frequency

    results = PtrFittingResults(
        anisotropy=float(result.anisotropy),
        k2=float(result.k2),
        alfa2=float(result.alfa2),
        r32=float(result.r32),
        kParallel=float(result.k_parallel),
        r2Amp=float(result.r2_amp),
        r2Phase=float(result.r2_phase),
        res_norm=float(result.residual_norm),
    )

    fitting_hash = compute_hash(payload)

    try:
        save_fitting(
            PlatformFittingPayload(
                hash=fitting_hash,
                results=results.model_dump(),
                amplitude=CurvePair(
                    experiment=format_for_echarts(freq, result.experiment_amplitude),
                    fit=format_for_echarts(freq, result.experiment_amplitude),
                ),
                phase=CurvePair(
                    experiment=format_for_echarts(freq, result.experiment_phase),
                    fit=format_for_echarts(freq, result.phase),
                ),
            ),
            authorization,
        )
    except PlatformUnavailable:
        raise HTTPException(status_code=502, detail="Failed to save fitting result")

    return PtrFittingResponse(hash=fitting_hash, results=results)