// Close the PV-Copilot AI-model menu when clicking anywhere outside it.
document.addEventListener("click", function (e) {
  document.querySelectorAll("details.pvc-llm-menu[open]").forEach(function (d) {
    if (!d.contains(e.target)) d.removeAttribute("open");
  });
});
