import hashlib
from typing import Annotated

from fastapi import Form, Header, HTTPException, APIRouter

from api.schemas.ptr.platform_fitting_payload import PlatformFittingPayload, CurvePair
from api.schemas.ptr.ptr_fitting_request import PtrFittingRequest
from api.schemas.ptr.ptr_fitting_response import PtrFittingResponse, PtrFittingResults
from api.utils.formaters import format_for_echarts
from domain.models.service.ptr_parameters import PtrConfiguration
from infrastructure.clients.platform_client import save_fitting, PlatformUnavailable, PlatformUnauthorized
from infrastructure.service.ptr_processors_builder import PtrProcessorBuilder
from joblib._multiprocessing_helpers import mp

router = APIRouter(prefix="/api/v1/ptr", tags=["ptr"])

def compute_hash(payload: PtrFittingRequest, file_content: bytes) -> str:
    # deterministycznie z całego wejścia (plik + parametry + n_start).
    # UploadFile nie serializuje się do JSON, więc parametry bez pliku, a plik jako jego zawartość
    parameters = payload.model_dump_json(exclude={"file"}).encode()
    return hashlib.sha256(parameters + b"\0" + file_content).hexdigest()

@router.post("/ptr-fitting", response_model=PtrFittingResponse)
async def ptr_fitting(
    # multipart/form-data: plik (UploadFile) nie może przyjść w ciele JSON
    payload: Annotated[PtrFittingRequest, Form()],
    authorization: str = Header(...),
):
    config = PtrConfiguration(
        l1=payload.l1,
        k1=payload.k1,
        alfa1=payload.alfa1,
        l2=payload.l2,
        rho_c=payload.rhoc2,
        alfa3=payload.alfa3,
        k3=payload.k3,
        d_pump=payload.d_pump,
        Q=payload.Q,
        anisotropy=payload.anisotropy,
        r21=payload.r21,
        phase_weight=payload.weight,
    )

    mp.set_start_method('spawn', force=True)

    file_content = await payload.file.read()

    try:
        builder = PtrProcessorBuilder().load_dat_data(
            file_source=file_content,
            already_normalized=payload.already_normalized,
            frequency_unit=payload.frequency_unit,
            max_frequency=payload.max_frequency,
            file_name=payload.file.filename or "przesłany plik",
        )
    except ValueError as e:  # zły format pliku albo nieznana jednostka
        raise HTTPException(status_code=422, detail=str(e))

    result = (builder
              .load_ptr_starting_configuration(config)
              .configure_start_finder()
              .set_outlier_threshold(payload.outlier_threshold)
              .set_number_of_starts(payload.n_start)
              .build()
              .process())

    freq = result.frequency

    results = PtrFittingResults(
        anisotropy=float(result.anisotropy),
        k3=float(result.k3),
        k2=float(result.k2),
        alfa2=float(result.alfa2),
        r32=float(result.r32),
        kParallel=float(result.k_parallel),
        r2Amp=float(result.r2_amp),
        r2Phase=float(result.r2_phase),
        res_norm=float(result.residual_norm),
    )

    fitting_hash = compute_hash(payload, file_content)

    try:
        save_fitting(
            PlatformFittingPayload(
                hash=fitting_hash,
                sample_name=payload.sample_name,
                results=results.model_dump(),
                amplitude=CurvePair(
                    experiment=format_for_echarts(freq, result.experiment_amplitude),
                    fit=format_for_echarts(freq, result.amplitude),
                ),
                phase=CurvePair(
                    experiment=format_for_echarts(freq, result.experiment_phase),
                    fit=format_for_echarts(freq, result.phase),
                ),
            ),
            authorization,
        )
    except PlatformUnauthorized as e:
        raise HTTPException(status_code=e.status_code, detail="Not authorized to save fitting result")
    except PlatformUnavailable:
        raise HTTPException(status_code=502, detail="Failed to save fitting result")

    return PtrFittingResponse(hash=fitting_hash, results=results)