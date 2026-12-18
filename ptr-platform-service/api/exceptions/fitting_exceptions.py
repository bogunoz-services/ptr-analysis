class FittingError(Exception):
    pass

class SaveFittingError(FittingError):
    pass

class GetFittingError(FittingError):
    pass

class FittingNotFoundError(FittingError):
    pass

class ListFittingsError(FittingError):
    pass
