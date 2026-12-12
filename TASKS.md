# Text-to-SQL with Clarification Engine

## Phase 1: Foundation

- [x] Inspect the development environment.
- [x] Create the project structure.
- [x] Configure Python dependencies.
- [x] Configure environment variables.
- [x] Create the SQLite database initialization script.
- [x] Create the academic schema.
- [x] Generate deterministic sample data.
- [x] Verify database connectivity and relationships with automated tests.
- [x] Document setup and execution instructions in README.md.

## Phase 2: Text-to-SQL

- [x] Integrate the official Gemini SDK through a configurable provider (mocked SDK tests; no live request).
- [x] Retrieve table, column, type, and foreign-key metadata from SQLite.
- [x] Implement and validate structured LLM responses.
- [x] Generate and validate SQL for clear questions.
- [ ] Test filters, sorting, aggregations, and joins.

## Phase 3: Clarification Engine

- [x] Define clear, clarification-needed, and unsupported result statuses.
- [x] Detect vague, incomplete, and unsupported requests using the live schema context.
- [x] Generate targeted clarification questions.
- [x] Incorporate custom clarification responses.
- [x] Preserve the original request and serialized clarification history.
- [x] Resolve the intended query after sufficient clarification.
- [x] Support multiple explicit clarification turns.
- [x] Test conversation-state management with mocked providers.
- [x] Block SQL generation until clarification is resolved; retain context when generation proceeds.

## Phase 4: Conversation Context Management

- [x] Create unique, explicit conversation state with ordered events.
- [x] Append user questions and record assistant clarifications and answers.
- [x] Serialize and restore validated state using dictionaries or JSON.
- [x] Preserve the active resolved request for follow-up understanding.
- [x] Resolve pronoun references and refinements using explicit conversation context.
- [x] Preserve prior filters when follow-up requests sort or limit results.
- [x] Keep separate conversations isolated and block unresolved SQL generation.
- [x] Cover conversation flows and provider failures with mocked tests.

## Phase 5: SQL Safety

- [x] Implement SQL parsing.
- [x] Restrict SQL previews to read-only SELECT queries.
- [x] Validate schema references.
- [x] Apply configurable result limits and report truncation accurately.
- [x] Execute permitted queries through read-only SQLite connections.
- [x] Revalidate SQL immediately before execution and gate execution on resolved clarification.
- [x] Add execution timeout and structured query results.
- [x] Handle provider and validation errors.
- [x] Test unsafe-query rejection, result limits, read-only access, timeouts, and workflow gating.

## Phase 6: Desktop Application

- [x] Build the CustomTkinter window.
- [x] Implement the conversation display.
- [x] Add the question input field and Send control.
- [x] Support clarification responses in the conversation input.
- [x] Add SQL preview.
- [x] Add the query-results table and execution status.
- [x] Add background processing, loading, and error states.
- [x] Integrate clarification, conversation context, SQL generation, validation, and execution.

## Phase 7: Testing and Delivery

- [x] Run final automated tests (126 passed).
- [x] Fix any final test failures.
- [x] Test the desktop send, clarification, SQL-generation, execution, and result-display workflow with mocked provider responses.
- [x] Verify original CLI question and clarification history remain together; verify desktop row rendering headlessly.
- [x] Update README.md with desktop launch instructions.
- [x] Document setup and configuration.
- [x] Report Gemini quota exhaustion and retry guidance without automatic long waits.
- [x] Preserve failed clarification input and require manual retries for quota limits.
- [x] Prepare demonstration questions.
- [x] Verify desktop entry-point startup in the available Windows environment.
- [ ] Test optional PyInstaller packaging.

## Phase 8: GUI Improvements

- [x] Format the SQL preview for readability and provide clipboard copy with a safe failure message.
- [x] Keep copying/formatting separate from validated read-only SQL execution.
- [x] Improve result headings, dynamic column sizing, alternating rows, and existing two-axis scrolling.
- [x] Display result counts, truncation, and an explicit empty-results message.
- [x] Export displayed result columns and rows to CSV with cancellation and file-error handling.
- [x] Style user and assistant messages distinctly and preserve pending conversation state on provider failures.
- [x] Verify new conversations use isolated state.
- [x] Show the configured database path and schema table names when available.
- [x] Present safe, actionable messages for quota, service, invalid-request, and network errors.
- [x] Add headless GUI tests for formatting, clipboard, CSV, rendering, error, and state behavior.
- [x] Run full tests and final build/dependency/worktree checks (143 passed).

## Phase 9: Windows Desktop Packaging

- [x] Add a separate build dependency manifest for PyInstaller.
- [x] Add a maintainable Windows windowed, one-folder PyInstaller specification.
- [x] Include only the synthetic starter database and exclude local `.env` configuration from packaging.
- [x] Resolve database resources from the source project or frozen bundle and resolve `.env` beside the executable.
- [x] Document build prerequisites, commands, output location, first-run configuration, and database behavior.
- [x] Test source/frozen resource paths and executable-directory configuration with mocked credentials.
- [x] Build the Windows one-folder distribution and verify the executable, bundled database, and absence of `.env` files.
- [x] Launch the packaged GUI and verify its main window starts and responds.
- [x] Run final full test, compile, dependency, and worktree checks (146 passed; compile, pip check, and diff checks clean).

## Phase 10: Repository Audit, Testing, and Demonstration

### Phase 10.1: Repository audit

- [x] Inspect the project guidance, documentation, dependencies, source, tests, packaging configuration, and Git state before editing.
- [x] Verify the existing baseline suite (146 passed) without live Gemini requests.
- [x] Inspect the bundled database and verify the packaged GUI starts.
- [x] Record that no confirmed runtime vulnerability required a source-code fix; document educational-use and provider privacy limitations.

### Phase 10.2: End-to-end and safety tests

- [x] Preserve existing mocked clear-query, clarification, follow-up, provider-failure, desktop, CSV, and read-only execution coverage.
- [x] Add temporary-database cases for `ALTER` and `CREATE` rejection and verify rejected statements leave the database unchanged.
- [x] Add a large-result regression test that checks the default 100-row cap and truncation indicator.
- [x] Run the complete suite after the added regression cases (149 passed).

### Phase 10.3: Security and reliability review

- [x] Review credential configuration, packaging exclusions, SQL validation, read-only execution, result limits, path resolution, error display, and conversation recovery.
- [x] Document that this educational project is not a production security guarantee and that question/clarification text and schema metadata go to the configured Gemini provider.

### Phase 10.4: Documentation

- [x] Expand the README project overview, technology stack, project layout, and limitations.
- [x] Link the README to the viva demonstration guide.

### Phase 10.5: Demonstration preparation

- [x] Add a viva walkthrough for a clear query, ambiguity, clarification, context-aware follow-up, SQL/results inspection, and CSV export.
- [x] Separate live Gemini-dependent steps from mocked workflow tests and local SQL/database checks.
- [x] Use the temporary-database safety regression as the reproducible disallowed-SQL demonstration.

### Phase 10.6: Final verification

- [x] Run `python -m pytest` (149 passed).
- [x] Run `python -m compileall -q src/text_to_sql scripts`.
- [x] Run `python -m pip check` (no broken requirements).
- [x] Run `git diff --check` and inspect final Git status and diff summary.
- [x] Verify `.env` remains ignored/untracked, no environment files are packaged, and source/bundled database hashes match.

## Phase 11: OpenAI Provider Integration

- [x] Verify the official Responses API, strict structured-output contract, and `gpt-4.1-mini` endpoint support in current OpenAI documentation; do not make live API requests.
- [x] Add the official OpenAI SDK as a runtime dependency and preserve the existing Gemini SDK.
- [x] Add explicit `AI_PROVIDER` selection with OpenAI as the default and configurable `AI_MODEL`.
- [x] Keep provider requests behind the existing `generate_json` contract and preserve SQL validation and read-only execution.
- [x] Add mocked OpenAI tests for configuration, selection, response handling, errors, clarification, and conversation context.
- [x] Update setup, launch, offline-test, billing, and troubleshooting documentation.
- [x] Run the complete suite (164 passed, 1 skipped), compile check, dependency check, and diff check.
- [x] Inspect the PyInstaller spec; provider SDK imports are static, so no hidden imports were added. Do not rebuild the executable as part of this change.
- [x] Verify `.env` is Git-ignored; do not read or edit it, and do not modify the database.

## Phase 12: OpenRouter Provider Integration

- [x] Verify the OpenRouter Chat Completions endpoint and structured-output guidance; identify catalog candidates without making live API requests.
- [x] Add OpenRouter as an explicit provider using the existing OpenAI-compatible SDK and strict JSON Schema response format.
- [x] Preserve OpenAI and Gemini provider selection and ensure provider errors do not trigger fallback.
- [x] Add mocked tests for configuration, provider selection, request/response handling, errors, clarification, and conversation context.
- [x] Document OpenRouter setup, model selection caveats, packaging configuration, and troubleshooting.
- [x] Run `python -m pytest` (181 passed, 1 skipped; one third-party deprecation warning).
- [x] Run `python -m compileall -q src\text_to_sql scripts` (passed).
- [x] Run `python -m pip check` (no broken requirements).
- [x] Run `git diff --check` (passed).
- [x] Inspect packaging implications; reuse the existing SDK, do not add a runtime dependency or rebuild the executable.
- [x] Preserve the real `.env`, academic database, Git index, and existing worktree changes.

## Phase 13: Synthetic Academic Database Expansion

- [x] Audit the existing SQLite schema, relationships, constraints, row counts, database paths, application access, and dataset-sensitive tests without making changes.
- [x] Create and verify a SQLite-consistent backup before modifying project files or database records.
- [x] Add a transactional, deterministic, idempotent seeding script without changing the existing initializer or schema.
- [x] Add focused tests for target counts, original-record preservation, valid relationships and ranges, rerun idempotency, and rollback on conflicting seed records.
- [x] Expand the existing database to 300 students, 1,186 enrollments, and 2,360 examinations while preserving departments and courses.
- [x] Update setup and viva demonstration documentation for the expanded data and schema-supported queries.
- [x] Run `python -m pytest` (190 passed, 1 skipped; one third-party deprecation warning).
- [x] Run `python -m compileall -q src\text_to_sql scripts`.
- [x] Run `python -m pip check` (no broken requirements).
- [x] Run `git diff --check` and verify database counts, backup preservation, foreign keys, value ranges, idempotency, and a read-only application query.

## Phase 14: Professional Dark Desktop UI

- [x] Inspect the existing CustomTkinter layout, event handlers, and GUI tests before editing.
- [x] Apply a dark visual theme with a clear project header, conversation panel, multiline query composer, and SQL/results cards.
- [x] Make clarification prompts and answer submission explicit while preserving the conversation/backend workflow.
- [x] Style SQL preview, result table, row striping, and scrolling for dark-mode readability; retain CSV export and conversation reset.
- [x] Update desktop GUI tests and README interaction guidance.
- [x] Run the complete test suite (191 passed, 1 skipped), desktop import, compilation, and `git diff --check` without live AI calls or project `.env` access.
- [x] Leave executable packaging unchanged.

## Phase 15: Switchable Desktop Appearance

- [x] Add a header control to switch between light and dark appearance.
- [x] Update chat message styles, result rows, and the results table when appearance changes.
- [x] Document the appearance control and add focused toggle tests.
- [x] Run desktop tests (30 passed, 1 skipped), compilation, and `git diff --check`.

## Phase 16: Windows Distribution Refresh

- [x] Audit the current distribution, runtime paths, provider selection, dependencies, and database without reading `.env` or modifying the database.
- [x] Build the one-folder executable from current sources and preserve the previous distribution as a timestamped backup.
- [x] Include the current synthetic database, runtime dependencies, and placeholder-only `.env.example`; verify no `.env` or project tests/source are bundled.
- [x] Verify packaged database counts, sorted read-only query, source hash, and embedded provider/GUI/SQL modules; full mocked suite passes (193 passed, one third-party deprecation warning) without live AI calls.
- [ ] Launch and visually verify the packaged GUI, theme, interactions, and restart behavior; blocked because Windows Application Control prevented the executable from starting on this host.
- [x] Add end-user and deployment documentation.
- [x] Run the requested test, compile, dependency, and diff checks; document the launch-verification limitation.

## Phase 17: Custom Database UI Preview

- [x] Add an in-window Custom Database section without changing database or query workflows.
- [x] Show the planned SQLite formats, Coming Soon badge, and feature roadmap note.
- [x] Keep Browse and Connect actions informational only, with no file or database access.
- [x] Run the automated tests (196 passed) and verify desktop startup and view navigation.

## Rules

- Work through the phases in order.
- Update this checklist as work progresses.
- Do not mark untested features as complete.
- Document blockers and required user actions.
- Preserve existing work.
- Keep the implementation appropriate for a minor project.
