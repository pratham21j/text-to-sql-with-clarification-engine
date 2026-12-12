# Windows Deployment

This guide builds and verifies the one-folder Windows distribution. It does
not make live AI requests, copy a real `.env`, or modify the academic database.

## Requirements

- Windows, with Python 3.11 or newer and the same architecture as the intended
  target computers.
- The project source, including `data\academic.db`.
- Network access only to install dependencies and later use the configured
  AI provider.

The runtime packages are listed in `requirements-runtime.txt`;
`requirements-build.txt` adds PyInstaller. A clean build environment is
recommended:

```powershell
python -m venv .venv-build
.\.venv-build\Scripts\Activate.ps1
python -m pip install -r requirements-build.txt
python -m pip check
```

Do not run the database initializer or seeder as part of packaging. The build
uses the existing `data\academic.db`; the desktop application queries its
packaged copy read-only and does not recreate or seed records at launch.

## Build without replacing the current output first

Build into a uniquely named staging directory. This leaves an existing
`dist\TextToSQL` distribution untouched while the new build is checked:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
$stageRoot = "dist\TextToSQL-staging-$stamp"
$workRoot = "build\TextToSQL-staging-$stamp"

python -m PyInstaller --clean --noconfirm `
  --distpath $stageRoot `
  --workpath $workRoot `
  packaging\text_to_sql.spec
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed.' }

Copy-Item .env.example (Join-Path "$stageRoot\TextToSQL" '.env.example')
```

Confirm that the staged folder contains `TextToSQL.exe`, `_internal`, and
`_internal\data\academic.db`. The placeholder-only `.env.example` is placed
beside the executable for easy first-run setup. The PyInstaller specification
includes the database and runtime imports, not `.env` or credentials.

Run the staged smoke checks before promotion. Check the `TextToSQL.exe`
process/window, open the packaged database read-only, and confirm the student
count is 300. Also check that no `.env` file or unexpected development files
are present. Automated provider and GUI workflow tests use mocks.

When the staged build is accepted, promote it while keeping the previous
distribution as a timestamped backup:

```powershell
$target = 'dist\TextToSQL'
$backup = "dist\TextToSQL.backup-$stamp"
if (Test-Path $target) { Move-Item $target $backup }
Move-Item (Join-Path "$stageRoot" 'TextToSQL') $target
```

The delivered executable is `dist\TextToSQL\TextToSQL.exe`. Keep the backup
until the final distribution has passed its smoke checks. If promotion or
validation fails, move the backup back to `dist\TextToSQL` after moving the
failed build aside; do not delete the backup.

## Configure a recipient's provider

The provided `.env.example` contains placeholder values only. In the extracted
distribution folder:

1. Copy `.env.example` to `.env` in the same folder as `TextToSQL.exe`.
2. Edit `.env` and choose exactly one provider:

   ```text
   AI_PROVIDER=openai
   AI_MODEL=gpt-4.1-mini
   OPENAI_API_KEY=your_openai_api_key
   ```

   For Gemini, set `AI_PROVIDER=gemini`, `GEMINI_MODEL`, and
   `GEMINI_API_KEY`. For OpenRouter, set `AI_PROVIDER=openrouter`,
   `AI_MODEL` to a model that supports the required structured output, and
   `OPENROUTER_API_KEY`.
3. Save `.env` privately. Never send it to the project author, commit it, or
   put it inside `_internal`.
4. Launch `TextToSQL.exe`.

The application can open without an API key, but it cannot process AI
questions until the selected provider is configured. It reports missing
configuration to the user. No credentials are required for local mocked
tests; no live request is part of the build.

## Verification commands

Run these from the project root:

```powershell
python -m pytest
python -m compileall -q src\text_to_sql scripts
python -m pip check
git diff --check
```

Use the packaged database for local verification only; do not initialize,
seed, or write to it. Verify the source database hash before and after the
build if preserving a particular dataset is important. The packaged copy
should match the source database at build time.

## Distribution contents and limitations

Distribute the complete `dist\TextToSQL` folder, not only the executable.
PyInstaller places Python, Tcl/Tk, CustomTkinter resources, and other runtime
dependencies in `_internal`. Keep that folder beside `TextToSQL.exe`.

This is a Windows one-folder build. It has not been tested on every Windows
release or hardware configuration. AI behavior requires the recipient's own
provider account, network access, model availability, and possibly paid API
usage. The specification does not assign a custom project icon. Do not make
live requests during offline packaging verification.

On the build host, Windows Application Control blocked the staged executable
before its window could open. The archive, resources, and database were
verified, but packaged GUI launch, visual theme rendering, and close/restart
behavior remain unverified on this machine. Test the distribution on a
Windows computer where this application is permitted to run; do not weaken
device security controls to work around the block.
