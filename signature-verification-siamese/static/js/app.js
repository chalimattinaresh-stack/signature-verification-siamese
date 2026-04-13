function bindPreview(inputId, previewId) {
    const input = document.getElementById(inputId);
    const preview = document.getElementById(previewId);

    if (!input || !preview) {
        return;
    }

    input.addEventListener("change", (event) => {
        const [file] = event.target.files;
        if (!file) {
            preview.src = "";
            preview.classList.add("hidden");
            return;
        }

        const url = URL.createObjectURL(file);
        preview.src = url;
        preview.classList.remove("hidden");
        preview.onload = () => URL.revokeObjectURL(url);
    });
}

bindPreview("reference_signature", "reference_preview");
bindPreview("test_signature", "test_preview");
