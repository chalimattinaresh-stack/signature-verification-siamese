function attachPreview(inputId, previewId) {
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

        const objectUrl = URL.createObjectURL(file);
        preview.src = objectUrl;
        preview.classList.remove("hidden");
        preview.onload = () => URL.revokeObjectURL(objectUrl);
    });
}

attachPreview("reference_signature", "reference_preview");
attachPreview("test_signature", "test_preview");
