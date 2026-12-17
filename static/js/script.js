
document.addEventListener("DOMContentLoaded", () => {

    const fileInput = document.getElementById("leaf_image");
    const dropArea = document.getElementById("dropArea");
    const previewContainer = document.getElementById("previewContainer");
    const uploadPlaceholder = document.getElementById("uploadPlaceholder");
    const imagePreview = document.getElementById("imagePreview");
    const fileName = document.getElementById("fileName");
    const uploadForm = document.getElementById("uploadForm");
    const detectButton = document.getElementById("detectButton");
    const loadingMessage = document.getElementById("loadingMessage");

    const MAX_SIZE = 8 * 1024 * 1024;
    const ALLOWED_TYPES = [
        "image/jpeg",
        "image/png"
    ];

    let previewUrl = null;

    if (!fileInput) return;

    // Validate selected image
    function validateFile(file) {

        if (!file) {
            return false;
        }

        if (!ALLOWED_TYPES.includes(file.type)) {
            alert("Please select a JPG, JPEG or PNG image.");
            return false;
        }

        if (file.size > MAX_SIZE) {
            alert("Image size must be less than 8 MB.");
            return false;
        }

        return true;
    }

    // Display image preview
    function displayPreview(file) {

        if (!validateFile(file)) {
            fileInput.value = "";
            resetPreview();
            return;
        }

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
        }

        previewUrl = URL.createObjectURL(file);

        imagePreview.src = previewUrl;
        fileName.textContent = file.name;

        uploadPlaceholder.classList.add("d-none");
        previewContainer.classList.remove("d-none");

        detectButton.disabled = false;
    }

    // Reset preview
    function resetPreview() {

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }

        imagePreview.removeAttribute("src");
        fileName.textContent = "";

        previewContainer.classList.add("d-none");
        uploadPlaceholder.classList.remove("d-none");

        detectButton.disabled = false;
    }

    // Handle normal file selection
    fileInput.addEventListener("change", () => {

        const file = fileInput.files[0];

        if (file) {
            displayPreview(file);
        }

    });

    // Drag over
    dropArea.addEventListener("dragover", (event) => {

        event.preventDefault();
        dropArea.classList.add("drag-over");

    });

    // Drag leave
    dropArea.addEventListener("dragleave", () => {

        dropArea.classList.remove("drag-over");

    });

    // Drop file
    dropArea.addEventListener("drop", (event) => {

        event.preventDefault();
        dropArea.classList.remove("drag-over");

        const file = event.dataTransfer.files[0];

        if (!file) return;

        const transfer = new DataTransfer();
        transfer.items.add(file);

        fileInput.files = transfer.files;

        displayPreview(file);

    });

    // Form submission and loading animation
    if (uploadForm) {

        uploadForm.addEventListener("submit", (event) => {

            const file = fileInput.files[0];

            if (!file || !validateFile(file)) {

                event.preventDefault();
                alert("Please select a valid leaf image before continuing.");
                return;
            }

            detectButton.disabled = true;

            detectButton.innerHTML = `
                <span class="spinner-border spinner-border-sm me-2"></span>
                Analyzing...
            `;

            loadingMessage.classList.remove("d-none");

        });

    }

    // Cleanup temporary preview URL
    window.addEventListener("beforeunload", () => {

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
        }

    });

});
