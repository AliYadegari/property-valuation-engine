from pydantic import BaseModel


class PropertyInput(BaseModel):
    Neighborhood: str
    OverallQual: int
    OverallCond: int
    GrLivArea: float
    LotArea: float
    PropertyAge: float
    RemodAge: float
    TotalBathrooms: float
    TotalPorchSF: float
    TotalSF: float
    HasGarage: int
    HasBasement: int
    HasFireplace: int
    HasPool: int
    GarageCars: float
    GarageArea: float
    YearBuilt: int
    YrSold: int
    MoSold: int


class PredictionResponse(BaseModel):
    estimated_price: float
    low_estimate: float
    high_estimate: float
    model: str
