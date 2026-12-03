"""Rutas de pacientes: registrar, consultar y mostrar el formulario."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.patient import PatientCreate, PatientRead
from app.services.patient_service import PatientService

router = APIRouter()

# Carpeta de plantillas: src/app/templates
templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")


def get_patient_service(db: Session = Depends(get_db)) -> PatientService:
    """Entrega un PatientService con la sesión de base de datos de la petición."""
    return PatientService(db)


@router.post("", response_model=PatientRead, status_code=status.HTTP_201_CREATED)
def create_patient(
    data: PatientCreate,
    response: Response,
    service: PatientService = Depends(get_patient_service),
) -> PatientRead:
    """Registra un paciente nuevo y responde 201 con el header Location."""
    patient = service.create(data)
    response.headers["Location"] = f"/pacientes/{patient.id}"
    return patient


# IMPORTANTE: /nuevo va ANTES de /{patient_id}; si no, FastAPI
# interpretaría "nuevo" como un id de paciente.
@router.get("/nuevo")
def new_patient_form(request: Request):
    """Nos muestra la página con el formulario de registro de paciente."""
    return templates.TemplateResponse(request, "patients/form.html")


@router.get("/{patient_id}", response_model=PatientRead)
def get_patient(
    patient_id: int,
    service: PatientService = Depends(get_patient_service),
) -> PatientRead:
    """Consulta un paciente por su id; responde 404 si no existe."""
    patient = service.get(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail="Paciente no encontrado")
    return patient