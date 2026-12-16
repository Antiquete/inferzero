#!/usr/bin/env bash
# Run against an isolated OCR server with a vision projector, e.g. --alias test-ocr --ctx 2048.
# The two-page fixture exercises the PDF wrapper; the official OCR task keeps the appended text.
set -euo pipefail
base=${1:-http://127.0.0.1:8090}
curl -fsS "$base/props" | jq -e '.ocr and .vision' >/dev/null
ctx=$(curl -fsS "$base/health" | jq -er '.n_ctx')
pdf="$(dirname "$0")/data/doc_sample.pdf"
id=$(curl -fsS -F "file=@$pdf" "$base/v1/files" | jq -er '.id')
reply=$(mktemp)
trap 'rm -f "$reply"; curl -fsS -X DELETE "$base/v1/files/$id" >/dev/null' EXIT

check_error() {
    local status
    status=$(jq -nc --arg id "$id" --arg task "$1" --argjson n "$2" \
        '{messages:[{role:"user",content:[{type:"file",file:{file_id:$id}},
         {type:"text",text:($task + (" x" * $n))}]}]}' |
        curl -sS -H 'Content-Type: application/json' --data-binary @- -o "$reply" -w '%{http_code}' \
            "$base/v1/chat/completions/input_tokens")
    [[ $status == 400 ]]
    jq -e "$3" "$reply" >/dev/null
}
check_error 'Extract the text in the image.' 0 '.error.message | contains("no single chat prompt")'
check_error 'Extract the text in the image. Page 1.' "$ctx" \
  '.error.type == "exceed_context_size_error" and .error.n_prompt_tokens > .error.n_ctx'
echo 'test_ocr_input: all passed'
