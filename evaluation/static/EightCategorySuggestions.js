"use strict";
// Only changes form controls following an explicit reviewer click.
// No network request, automatic save, or bulk acceptance.
const quickButtons = Array.from(document.querySelectorAll(".quick-confirm"));
const rowIds = new Set(quickButtons.map((button) => button.dataset.row));
rowIds.forEach((row) => {
    const label = document.getElementById("label" + row);
    const confidence = document.getElementById("confidence" + row);
    if (!label || !confidence) return;
    const rowButtons = quickButtons.filter((button) => button.dataset.row === row);
    const refresh = () => {
        rowButtons.forEach((button) => {
            const chosen = label.value === button.dataset.category &&
                confidence.value === button.dataset.confidence;
            button.classList.toggle("chosen", chosen);
            button.setAttribute("aria-pressed", chosen ? "true" : "false");
        });
    };
    rowButtons.forEach((button) => {
        button.addEventListener("click", () => {
            label.value = button.dataset.category;
            confidence.value = button.dataset.confidence;
            refresh();
        });
    });
    label.addEventListener("change", refresh);
    confidence.addEventListener("change", refresh);
    refresh();
});
