.PHONY: up down load generate

SHELL := /bin/bash
CH := docker compose exec -T clickhouse clickhouse-client
MAX_TOKENS ?= 16
CHAT ?= 0
MODEL ?= qwen3
export MAX_TOKENS CHAT MODEL
override QWEN_SQL_PROMPT := $(value PROMPT)
export QWEN_SQL_PROMPT
PROMPT_INPUT := --external --file=- --name=_qwen_prompt --structure='blob String' --format=RawBLOB

up:
	docker compose up -d --wait

down:
	docker compose down

load:
	$(CH) --queries-file /llm.sql \
		/tmp/qwen3_fetch_shards.sql /tmp/qwen3_plan_headers.sql \
		/tmp/qwen3_fetch_header_ranges.sql /tmp/qwen3_fetch_header.sql \
		/tmp/qwen3_plan_weights.sql /tmp/qwen3_fetch_weights.sql /tmp/qwen3_finalize_model.sql

generate:
	@$(CH) --database=qwen3 --param_model="$$MODEL" --param_max_tokens="$$MAX_TOKENS" --param_chat="$$CHAT" \
		-q 'WITH (SELECT left(blob, length(blob) - 1) FROM _qwen_prompt) AS input SELECT * FROM llm_generate_result(model = {model:String}, prompt = input, max_tokens = {max_tokens:UInt32}, chat = {chat:Bool}) FORMAT Vertical' \
		$(PROMPT_INPUT) <<< "$$QWEN_SQL_PROMPT"
