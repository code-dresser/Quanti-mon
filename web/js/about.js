// Store reversed pieces so no plain email string exists in HTML or JS source.
// Example: "alex" -> "xela", "gmail.com" -> "moc.liamg"
const USER_REV = "lap.cam";
const DOMAIN_REV = "moc.liamnotorp";

function buildEmail() {
  const rev = (s) => [...s].reverse().join("");
  return `${rev(USER_REV)}@${rev(DOMAIN_REV)}`;
}

export function mountAbout(root) {
  const btn = root.querySelector("#copy-email-btn");
  if (!btn) return;

  let resetTimer = null;

  const onClick = async () => {
    const email = buildEmail();
    clearTimeout(resetTimer);

    try {
      await navigator.clipboard.writeText(email);
      btn.textContent = "Email copied! ✓";
      btn.classList.add("is-copied");
      resetTimer = setTimeout(() => {
        btn.textContent = "✉ Say hi!";
        btn.classList.remove("is-copied");
      }, 2200);
    } catch {
      // Fallback if clipboard permissions are blocked: reveal address directly
      btn.textContent = email;
    }
  };

  btn.addEventListener("click", onClick);

  // Clean up timer if the visitor navigates away before the reset finishes
  return () => {
    clearTimeout(resetTimer);
    btn.removeEventListener("click", onClick);
  };
}