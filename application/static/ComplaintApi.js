/* Same-origin JSON submission; the original HTML form remains the fallback
   when JavaScript is disabled. Never retry an ambiguous network outcome. */
(() => {
    "use strict";
    const form = document.getElementById("complaint-form");
    if (!form || typeof fetch !== "function") return;
    const feedback = document.getElementById("submission-feedback");
    const button = form.querySelector("button[type=submit]");
    let pending = false;
    const show = (message, retry = false) => {
        feedback.hidden = false;
        feedback.textContent = message;
        if (retry) {
            pending = false;
            button.disabled = false;
            form.removeAttribute("aria-busy");
        }
    };
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (pending) return;
        pending = true;
        button.disabled = true;
        form.setAttribute("aria-busy", "true");
        show("Submitting and preparing AI recommendations. Please wait.");
        try {
            const response = await fetch(form.dataset.apiUrl, {
                method: "POST",
                credentials: "same-origin",
                cache: "no-store",
                redirect: "error",
                headers: {
                    "Content-Type": "application/json",
                    "X-CSRF-Token": form.elements.namedItem("csrf").value
                },
                body: JSON.stringify({description: form.elements.namedItem("description").value})
            });
            if (response.status === 201) {
                const receipt = await response.json();
                if (/^SC-[0-9A-F]{32}$/.test(receipt.reference) &&
                    receipt.detailUrl === "/student/complaints/" + receipt.reference) {
                    window.location.assign(receipt.detailUrl);
                    return;
                }
            }
            if ([400, 413, 415].includes(response.status)) {
                show("The request was rejected. Check the complaint text or refresh the form before trying again.", true);
                return;
            }
            if ([401, 403].includes(response.status)) {
                show("Your session does not have access. Sign in again and check Your complaints.");
                form.removeAttribute("aria-busy");
                return;
            }
            show("Submission could not be confirmed. Open Your complaints to check whether it was saved before trying again.");
        } catch (_) {
            show("Connection interrupted. Open Your complaints to check whether it was saved before trying again.");
        }
        form.removeAttribute("aria-busy");
    });
})();
