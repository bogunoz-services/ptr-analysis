from fastapi import APIRouter, Depends

from api.auth import AuthenticatedUser, get_current_user
from api.deps import get_fitting_service
from api.exceptions.fitting_exceptions import SaveFittingError, GetFittingError, FittingNotFoundError, ListFittingsError
from api.schemas.fitting.fitting_response import FittingResponse, FittingUser
from api.schemas.fitting.list_fittings_request import ListFittingsRequest
from api.schemas.fitting.list_fittings_response import ListFittingsResponse, FittingListItem
from api.schemas.fitting.save_fitting_request import SaveFittingRequest, FittingResults, CurvePair
from domain.models.fitting import Fitting
from domain.services.fitting_service import FittingService

router = APIRouter(prefix="/api/v1/fittings", tags=["fittings"])


def _to_user(fitting: Fitting) -> FittingUser:
    return FittingUser(
        uid=fitting.user_uid,
        display_name=fitting.user_name,
        avatar_url=fitting.user_avatar_url,
    )


def _to_results(fitting: Fitting) -> FittingResults:
    return FittingResults(
        anisotropy=fitting.anisotropy,
        k3=fitting.k3,
        k2=fitting.k2,
        alfa2=fitting.alfa2,
        r32=fitting.r32,
        kParallel=fitting.k_parallel,
        r2Amp=fitting.r2_amp,
        r2Phase=fitting.r2_phase,
        res_norm=fitting.res_norm,
    )


@router.post("/save-fitting")
def save_fitting(
    payload: SaveFittingRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    fitting_service: FittingService = Depends(get_fitting_service),
):
    try:
        # Autor wyniku pochodzi z tokenu zweryfikowanego przez get_current_user
        fitting = Fitting(
            id=None,
            hash=payload.hash,
            sample_name=payload.sample_name,
            created_at=None,
            user_uid=user.uid,
            user_name=user.name,
            user_avatar_url=user.avatar_url,
            anisotropy=payload.results.anisotropy,
            k3=payload.results.k3,
            k2=payload.results.k2,
            alfa2=payload.results.alfa2,
            r32=payload.results.r32,
            k_parallel=payload.results.kParallel,
            r2_amp=payload.results.r2Amp,
            r2_phase=payload.results.r2Phase,
            res_norm=payload.results.res_norm,
            amplitude_experiment=payload.amplitude.experiment,
            amplitude_fit=payload.amplitude.fit,
            phase_experiment=payload.phase.experiment,
            phase_fit=payload.phase.fit,
        )
        fitting_service.save_fitting(fitting)
    except Exception as e:
        raise SaveFittingError(e)

    return {"ok": True}


@router.post("/list-fittings", response_model=ListFittingsResponse)
def list_fittings(
    payload: ListFittingsRequest,
    fitting_service: FittingService = Depends(get_fitting_service),
) -> ListFittingsResponse:
    try:
        fittings, total = fitting_service.list_fittings(
            filters=payload.filters,
            sorting=payload.sorting,
            page_index=payload.page_index,
            page_size=payload.page_size,
        )

        items: list[FittingListItem] = []
        for f in fittings:
            items.append(
                FittingListItem(
                    hash=f.hash,
                    sample_name=f.sample_name,
                    created_at=f.created_at,
                    user=_to_user(f),
                    results=_to_results(f),
                )
            )

        return ListFittingsResponse(
            items=items,
            total=total,
            page_index=payload.page_index,
            page_size=payload.page_size,
        )
    except Exception as e:
        raise ListFittingsError(e)


@router.get("/get-users", response_model=list[FittingUser])
def get_users(
    fitting_service: FittingService = Depends(get_fitting_service),
) -> list[FittingUser]:
    try:
        return [
            FittingUser(uid=uid, display_name=name, avatar_url=avatar_url)
            for uid, name, avatar_url in fitting_service.list_users()
        ]
    except Exception as e:
        raise ListFittingsError(e)


@router.get("/{fitting_hash}", response_model=FittingResponse)
def get_fitting(
    fitting_hash: str,
    fitting_service: FittingService = Depends(get_fitting_service),
) -> FittingResponse:
    try:
        fitting = fitting_service.get_fitting(fitting_hash)
    except Exception as e:
        raise GetFittingError(e)

    if fitting is None:
        raise FittingNotFoundError(fitting_hash)

    return FittingResponse(
        hash=fitting.hash,
        sample_name=fitting.sample_name,
        created_at=fitting.created_at,
        user=_to_user(fitting),
        results=_to_results(fitting),
        amplitude=CurvePair(experiment=fitting.amplitude_experiment, fit=fitting.amplitude_fit),
        phase=CurvePair(experiment=fitting.phase_experiment, fit=fitting.phase_fit),
    )
