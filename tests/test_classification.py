"""Pruebas de la capa de clasificación: esquemas de la API (Task 3.1)."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from app.ml import schemas as ml_schemas
from app.models.classification import Classification
from app.models.patient import Patient  # noqa: F401 (necesario para resolver la relación)
from app.schemas.classification import ClassificationInput, ClassificationOutput


def _build_classification(result: int, risk_score: float = 0.8) -> Classification:
    """Construye un registro ORM en memoria (sin sesión de base de datos)."""
    return Classification(
        id=1,
        patient_id=7,
        age=50,
        ap_hi=130,
        ap_lo=85,
        cholesterol=2,
        gluc=1,
        smoke=0,
        alco=0,
        active=1,
        height=170,
        weight=72.5,
        classification_result=result,
        risk_score=risk_score,
        classification_date=datetime(2026, 12, 18, 10, 30),
    )


def test_classification_input_reuses_ml_schema():
    """ClassificationInput es el mismo esquema del Modelo de clasificación."""
    assert ClassificationInput is ml_schemas.ClassificationInput


def test_output_has_only_the_expected_fields():
    """La respuesta expone solo id, patient_id y los 3 campos de resultado."""
    assert set(ClassificationOutput.model_fields) == {
        "id",
        "patient_id",
        "classification_result",
        "risk_score",
        "classification_date",
    }


@pytest.mark.parametrize(
    ("stored_value", "expected_label"),
    [(1, "riesgo"), (0, "no_riesgo")],
)
def test_output_maps_stored_int_to_label(stored_value, expected_label):
    """El entero guardado en la BD (0/1) se expone como etiqueta."""
    output = ClassificationOutput.model_validate(_build_classification(stored_value))

    assert output.classification_result == expected_label
    assert output.patient_id == 7
    assert output.risk_score == 0.8


def test_output_accepts_label_directly():
    """También acepta la etiqueta ya traducida (por ejemplo, al reconstruir el JSON)."""
    output = ClassificationOutput(
        id=1,
        patient_id=7,
        classification_result="no_riesgo",
        risk_score=0.1,
        classification_date=datetime(2026, 12, 18),
    )

    assert output.classification_result == "no_riesgo"


@pytest.mark.parametrize("invalid_result", [2, -1, "alto", "prediccion"])
def test_output_rejects_invalid_result(invalid_result):
    """Solo se aceptan 0/1 o las etiquetas 'riesgo'/'no_riesgo'."""
    with pytest.raises(ValidationError):
        ClassificationOutput(
            id=1,
            patient_id=7,
            classification_result=invalid_result,
            risk_score=0.5,
            classification_date=datetime(2026, 12, 18),
        )


@pytest.mark.parametrize("invalid_score", [-0.01, 1.01])
def test_output_rejects_risk_score_out_of_range(invalid_score):
    """risk_score debe estar en [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        ClassificationOutput.model_validate(
            _build_classification(1, risk_score=invalid_score)
        )
