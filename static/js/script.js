// ===== Dark Mode / Light Mode Toggle =====
const htmlElement = document.documentElement;
const themeToggleBtn = document.getElementById("theme-toggle");

function applyTheme(theme) {
    htmlElement.setAttribute("data-theme", theme);
    localStorage.setItem("smart-spam-theme", theme);

    if (themeToggleBtn) {
        const icon = themeToggleBtn.querySelector(".theme-icon");
        const label = themeToggleBtn.querySelector(".theme-label");
        if (theme === "dark") {
            icon.textContent = "☀️";
            label.textContent = "Light";
        } else {
            icon.textContent = "🌙";
            label.textContent = "Dark";
        }
    }
}

// Load saved theme immediately when page loads
const savedTheme = localStorage.getItem("smart-spam-theme") || "light";
applyTheme(savedTheme);

if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
        const currentTheme = htmlElement.getAttribute("data-theme");
        const newTheme = currentTheme === "dark" ? "light" : "dark";
        applyTheme(newTheme);
    });
}

// ===== Clear Input Button =====
const clearBtn = document.getElementById("clear-btn");
const emailTextarea = document.getElementById("email_content");

if (clearBtn && emailTextarea) {
    clearBtn.addEventListener("click", () => {
        emailTextarea.value = "";
        emailTextarea.focus();
    });
}

// ===== Loading Indicator on Form Submit =====
const spamForm = document.getElementById("spam-form");
const checkBtn = document.getElementById("check-btn");
const loadingSpinner = document.getElementById("loading-spinner");

if (spamForm && checkBtn && loadingSpinner) {
    spamForm.addEventListener("submit", () => {
        if (emailTextarea && emailTextarea.value.trim() !== "") {
            checkBtn.disabled = true;
            loadingSpinner.style.display = "inline-block";
            checkBtn.querySelector(".btn-text").textContent = "Analyzing...";
        }
    });

    // Reset button state if user navigates back via browser history
    window.addEventListener("pageshow", () => {
        checkBtn.disabled = false;
        loadingSpinner.style.display = "none";
        checkBtn.querySelector(".btn-text").textContent = "Check Email";
    });
}

// ===== Confirmation for Clear All History =====
function confirmClearHistory() {
    return confirm("Are you sure you want to delete ALL prediction history? This action cannot be undone.");
}