"""Esquemas Pydantic para el modelo de Paciente."""

from typing import Literal

from pydantic import BaseModel, Field


class PatientCreate(BaseModel):
    """Datos requeridos para registrar un nuevo paciente."""

    name: str = Field(min_length=1, max_length=100)
    gender: Literal["M", "F"]


class PatientRead(BaseModel):
    """Datos devueltos al consultar un paciente."""

    id: int
    name: str
    gender: Literal["M", "F"]

    model_config = {"from_attributes": True}
    
    
    
    
    
    