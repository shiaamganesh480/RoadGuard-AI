# Initial Environment Check

Checked in the project workspace on 2026-12-02.

| Component | Observed state | Impact |
|---|---|---|
| Python | 3.10, 3.14 and 3.15 are registered; active `python` is 3.15.2 | Required Python 3.11 is not installed (`py -3.11` fails). |
| AI/API packages | `torch`, `ultralytics`, `cv2`, `numpy`, `fastapi`, `sqlalchemy`, `pydantic`, `onnx`, `pytest` not importable in active Python | Install into a dedicated Python 3.11 virtual environment when available. |
| Docker, adb, Gradle | Commands not found | Cannot start the database container or build/run Android here yet. |
| Android SDK variables | `ANDROID_HOME`, `ANDROID_SDK_ROOT`, `JAVA_HOME` unset | Android build environment is not configured. `java -version` did not return during the bounded check, so JDK usability remains unverified. |
| Datasets and weights | None present in the initially empty workspace | No dataset downloads or fabricated model outputs. |

Python 3.11 installation is an environment prerequisite rather than a repository change. After installing it and Docker Desktop, run from the workspace:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
docker compose up -d db
docker compose ps
```

The first runnable service is the database container. API routes and migrations are implemented in the backend phase.
