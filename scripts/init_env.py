"""Create local credentials once. Never reset an existing installation."""
import os
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
template = (root / ".env.example").read_text(encoding="utf-8")
for field in ("ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD"):
    template = template.replace(f"{field}=\n", f"{field}={secrets.token_urlsafe(32)}\n")
try:
    fd = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    print("Файл .env уже есть. Настройки сохранены без изменений.")
else:
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(template)
    print("Готово. Логин и пароль для /auth/login лежат в .env.")
