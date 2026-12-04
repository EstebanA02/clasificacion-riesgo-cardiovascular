// Funciones reutilizables de validación y mensajes de error (JavaScript vanilla).

// Devuelve true si el texto no está vacío (ignora espacios).
function isNotEmpty(value) {
  return value.trim().length > 0;
}

// Marca un campo como inválido y muestra el mensaje debajo de él.
function showFieldError(input, message) {
  input.classList.add("is-invalid");
  const feedback = input.parentElement.querySelector(".invalid-feedback");
  if (feedback) {
    feedback.textContent = message;
  }
}

// Quita todos los errores que se hayan mostrado en el formulario.
function clearErrors(form) {
  form.querySelectorAll(".is-invalid").forEach((el) => el.classList.remove("is-invalid"));
  form.querySelectorAll(".invalid-feedback").forEach((el) => (el.textContent = ""));
  const formError = form.querySelector("#form-error");
  if (formError) {
    formError.textContent = "";
    formError.classList.add("d-none");
  }
}

// Muestra un error general del formulario (por ejemplo, fallo del servidor).
function showFormError(message) {
  const formError = document.getElementById("form-error");
  if (formError) {
    formError.textContent = message;
    formError.classList.remove("d-none");
  }
}

// Muestra los errores 422 que devuelve el servidor, cada uno en su campo.
function showServerErrors(errors) {
  (errors || []).forEach((error) => {
    const fieldName = error.loc[error.loc.length - 1];
    const input = document.getElementById(fieldName);
    if (input) {
      showFieldError(input, error.msg);
    } else {
      showFormError(error.msg);
    }
  });
}