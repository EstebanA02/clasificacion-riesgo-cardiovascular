"""Esquemas Pydantic de la API de clasificación.

ClassificationInput se reutiliza tal cual desde el Modelo de clasificación
(app.ml.schemas) para tener una única fuente de verdad de las 11
características y sus rangos. ClassificationOutput es la respuesta de la
API: a diferencia del esquema homónimo de app.ml.schemas, incluye id y
patient_id porque representa un registro ya guardado.
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml.schemas import ClassificationInput

__all__ = ["ClassificationInput", "ClassificationOutput"]

# La BD guarda classification_result como entero (0/1); la API lo expone
# como etiqueta (ver design.md, sección de terminología).
RESULT_LABELS = {0: "no_riesgo", 1: "riesgo"}


class ClassificationOutput(BaseModel):
    """Clasificación guardada, tal como la devuelve la API."""

    id: int
    patient_id: int
    classification_result: Literal["riesgo", "no_riesgo"]
    risk_score: Annotated[float, Field(ge=0.0, le=1.0)]
    classification_date: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_validator("classification_result", mode="before")
    @classmethod
    def map_result_to_label(cls, value: Any) -> Any:
        """Convierte el entero guardado en la BD (0/1) en su etiqueta.

        Cualquier otro valor pasa sin cambios para que la validación del
        Literal lo acepte (etiqueta válida) o lo rechace (valor inválido).
        """
        if isinstance(value, int):
            return RESULT_LABELS.get(value, value)
        return value
