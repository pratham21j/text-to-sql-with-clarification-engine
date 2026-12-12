# TextToSQL User Guide

TextToSQL turns natural-language questions into read-only queries against the
included synthetic academic database. It displays the generated SQL and query
results, and can export the currently displayed results to CSV.

## First launch

1. Extract the complete `TextToSQL` distribution folder to a location you can
   access. Keep `_internal` beside `TextToSQL.exe`; Python and VS Code are not
   needed on the recipient's computer.
2. Copy `.env.example` to `.env` in the same folder as `TextToSQL.exe`.
3. Open `.env` in a text editor. The template selects OpenAI by default:

   ```text
   AI_PROVIDER=openai
   AI_MODEL=gpt-4.1-mini
   OPENAI_API_KEY=your_openai_api_key
   ```

   Replace the placeholder with your own provider API key. Alternatively,
   configure Gemini with `AI_PROVIDER=gemini`, `GEMINI_MODEL`, and
   `GEMINI_API_KEY`; or OpenRouter with `AI_PROVIDER=openrouter`,
   `AI_MODEL`, and `OPENROUTER_API_KEY`.
4. Save `.env` and launch `TextToSQL.exe`.

Keep `.env` private. Do not share it, upload it, or put it in a public folder.
The application does not include or provide API keys. Provider usage may incur
costs according to the provider's account and model. If the key or model is
missing, the application gives a configuration error; no API request is made
until you submit a question.

## Ask a question

Type a question about the academic database in the question field and choose
**Generate Query** (or press Ctrl+Enter). For example:

- `Show all CSE students.`
- `Show students with CGPA above 8, sorted by CGPA descending.`
- `Count the students in each department.`

The application analyzes the question using the configured provider and the
database schema. A clear request proceeds to SQL generation. If an important
detail is ambiguous or incomplete, the conversation shows a clarification
question; enter your answer in the same field and submit it. The original
question and clarification answers remain together in the active conversation.

Follow-up requests can refer to the current conversation, such as asking to
sort or limit the prior results. Use **Clear Conversation** to start a separate
conversation. Conversation history is held in memory and is not saved when the
application closes.

## Review SQL and results

After a query is accepted, review the SQL preview and the results table. The
application validates SQL before execution and again immediately before running
it. Only supported read-only SELECT queries are allowed; unsupported or
modifying SQL is rejected. Results are limited to 100 rows by default, and the
status reports when results are truncated.

The included database is synthetic. The packaged database is opened read-only;
launching, querying, closing, and restarting the application do not seed,
reset, or change its records.

## Export results

Choose **Export CSV** in the results area. Select a destination and filename
in the save dialog. The export contains the columns and rows currently
displayed; it does not rerun the query. Cancel the dialog to leave files
unchanged.

## Appearance and closing

The application starts in dark mode. Use the appearance control in the header
to switch between dark and light mode. Close the window normally to exit.
Reopening the app loads the packaged database again but does not restore the
previous conversation.

## Troubleshooting

- **API key/model missing:** confirm `.env` is beside `TextToSQL.exe`, has no
  extra file extension, and contains settings for the selected `AI_PROVIDER`.
- **Provider/network/quota error:** verify network access, key validity,
  account quota, and that the configured model supports structured output.
  The application does not silently switch providers.
- **Database unavailable:** re-extract the full distribution and keep
  `_internal` beside the executable. Do not move or edit
  `_internal\data\academic.db`.
- **CSV save failure:** choose a writable destination and confirm the file is
  not locked by another application.
- **No results:** review the generated SQL and try a more specific question.

For build and first-run configuration details, see
[DEPLOYMENT.md](./DEPLOYMENT.md).
