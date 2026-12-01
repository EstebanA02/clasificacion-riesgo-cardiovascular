"""Servicio de pacientes: registrar y consultar."""

from sqlalchemy.orm import Session

from app.models.patient import Patient
from app.schemas.patient import PatientCreate


class PatientService:
    """Lógica para guardar y consultar pacientes en la base de datos."""

    def __init__(self, db: Session) -> None:
        """Recibe la sesión de base de datos con la que trabajará."""
        self.db = db

    def create(self, data: PatientCreate) -> Patient:
        """Guarda un paciente nuevo y lo devuelve con su id asignado."""
        patient = Patient(name=data.name, gender=data.gender)
        self.db.add(patient)
        self.db.commit()
        self.db.refresh(patient)
        return patient

    def get(self, patient_id: int) -> Patient | None:
        """Busca un paciente por su id; devuelve None si no existe."""
        return self.db.get(Patient, patient_id)