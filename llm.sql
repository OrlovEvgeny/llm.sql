-- make load runs this file and the import queries it emits in dependency order.

-- Model tables and catalog

CREATE DATABASE IF NOT EXISTS qwen3;
USE qwen3;

-- Model configuration parsed and asserted from HuggingFace config.json
CREATE TABLE IF NOT EXISTS qwen3.model_config (
    id UInt8,
    hidden_size UInt32,
    num_hidden_layers UInt32,
    num_attention_heads UInt32,
    num_key_value_heads UInt32,
    head_dim UInt32,
    intermediate_size UInt32,
    vocab_size UInt32,
    rms_norm_eps Float64,
    rope_theta Float64,
    tie_word_embeddings UInt8,
    raw_json String
) ENGINE = ReplacingMergeTree()
ORDER BY id;

-- Safetensors files, shard headers, and parsed tensor index
CREATE TABLE IF NOT EXISTS qwen3.safetensors_files (path String)
ENGINE = MergeTree ORDER BY path;

CREATE TABLE IF NOT EXISTS qwen3.safetensors_shards (path String)
ENGINE = MergeTree ORDER BY path;

CREATE TABLE IF NOT EXISTS qwen3.safetensors_headers (
    path String,
    header_len UInt64,
    header_json String
) ENGINE = MergeTree ORDER BY path;

CREATE TABLE IF NOT EXISTS qwen3.tensors_index (
    name String,
    dtype String,
    shape Array(UInt64),
    begin_offset UInt64,
    end_offset UInt64,
    abs_begin UInt64,
    abs_end UInt64,
    layer UInt8,
    short_name LowCardinality(String),
    path String
) ENGINE = MergeTree()
ORDER BY (layer, short_name, name);

ALTER TABLE qwen3.tensors_index ADD COLUMN IF NOT EXISTS path String;

-- Raw tensor rows decoded from BF16 -> Float32
CREATE TABLE IF NOT EXISTS qwen3.weights_raw (
    layer UInt8,
    name LowCardinality(String),
    row UInt32,
    v Array(Float32)
) ENGINE = MergeTree()
ORDER BY (layer, name, row);

CREATE TABLE IF NOT EXISTS qwen3.weights_import (revision String)
ENGINE = MergeTree ORDER BY revision;

-- Packed transformer layers (one row per layer 0..27)
-- Shapes:
--   attn_norm, ffn_norm: [1024]
--   q_norm, k_norm:      [128]
--   wq:                  [2048][1024]
--   wk, wv:              [1024][1024]
--   wo:                  [1024][2048]
--   w_gate, w_up:        [3072][1024]
--   w_down:              [1024][3072]
CREATE TABLE IF NOT EXISTS qwen3.layers (
    l UInt8,
    attn_norm Array(Float32),
    q_norm Array(Float32),
    k_norm Array(Float32),
    ffn_norm Array(Float32),
    wq Array(Array(Float32)),
    wk Array(Array(Float32)),
    wv Array(Array(Float32)),
    wo Array(Array(Float32)),
    w_gate Array(Array(Float32)),
    w_up Array(Array(Float32)),
    w_down Array(Array(Float32))
) ENGINE = MergeTree()
ORDER BY l;

-- Final RMSNorm weight: [1024]
CREATE TABLE IF NOT EXISTS qwen3.final_norm (
    id UInt8,
    w Array(Float32)
) ENGINE = MergeTree()
ORDER BY id;

-- Precomputed RoPE tables (cos/sin [128] per position, HF rotate_half layout)
CREATE TABLE IF NOT EXISTS qwen3.rope (
    pos UInt32,
    cos Array(Float32),
    sin Array(Float32)
) ENGINE = MergeTree()
ORDER BY pos;

-- Vocabulary embeddings (also used as the tied lm_head).
CREATE TABLE IF NOT EXISTS qwen3.vocab (
    id UInt32,
    emb Array(Float32)
) ENGINE = MergeTree()
ORDER BY id;

-- Chunked vocabulary embeddings for fast parallel lm_head matvec (~2048 rows/chunk)
CREATE TABLE IF NOT EXISTS qwen3.vocab_chunks (
    chunk_id UInt16,
    ids Array(UInt32),
    embs Array(Array(Float32))
) ENGINE = MergeTree()
ORDER BY chunk_id;

-- Inference profiles reference per-model dictionaries. The loader below
-- registers Qwen3-0.6B, and other compatible loaders can register their own.
CREATE TABLE IF NOT EXISTS qwen3.llm_models (
    model String,
    spec Tuple(
        geometry Tuple(width UInt32, intermediate UInt32, head_dim UInt32,
                       query_heads UInt32, kv_heads UInt32, rms_eps Float64),
        layers UInt16,
        vocab_size UInt32,
        context_size UInt32,
        bos UInt32,
        eos Array(UInt32),
        final_norm Array(Float32),
        added_pattern String,
        chat_prefix String,
        chat_suffix String
    )
) ENGINE = ReplacingMergeTree ORDER BY model;

CREATE OR REPLACE VIEW qwen3.llm_model AS
WITH {model:String} AS requested
SELECT any(spec) AS profile
FROM qwen3.llm_models FINAL
WHERE model = requested
HAVING NOT throwIf(count() != 1, 'Unknown model. See qwen3.llm_models for loaded model IDs')
   AND NOT throwIf(
       profile.layers = 0 OR profile.vocab_size = 0
       OR profile.context_size = 0 OR profile.geometry.width = 0 OR profile.geometry.intermediate = 0
       OR profile.geometry.head_dim = 0 OR profile.geometry.head_dim % 2 != 0
       OR profile.geometry.kv_heads = 0 OR profile.geometry.query_heads = 0
       OR profile.geometry.query_heads % greatest(profile.geometry.kv_heads, 1) != 0
       OR NOT isFinite(profile.geometry.rms_eps) OR profile.geometry.rms_eps <= 0
       OR length(profile.final_norm) != profile.geometry.width
       OR profile.bos >= profile.vocab_size OR arrayExists(token -> token >= profile.vocab_size, profile.eos)
       OR empty(profile.added_pattern),
       'Invalid inference model profile');

-- Hugging Face assets and byte-range requests

CREATE OR REPLACE FUNCTION qwen_revision AS () -> 'c1899de289a04d12100db370d81485cdf75e47ca';
CREATE OR REPLACE FUNCTION qwen_asset AS asset ->
    concat('https://huggingface.co/Qwen/Qwen3-0.6B/resolve/', qwen_revision(), '/', asset);
CREATE OR REPLACE FUNCTION qwen_range_url AS (asset, first_byte, last_byte) ->
    concat(qwen_asset(asset), '?qwen3_range=', toString(first_byte), '-', toString(last_byte));

TRUNCATE TABLE qwen3.model_config;
INSERT INTO qwen3.model_config
SELECT
    1,
    JSONExtractUInt(json, 'hidden_size'),
    JSONExtractUInt(json, 'num_hidden_layers'),
    JSONExtractUInt(json, 'num_attention_heads'),
    JSONExtractUInt(json, 'num_key_value_heads'),
    JSONExtractUInt(json, 'head_dim'),
    JSONExtractUInt(json, 'intermediate_size'),
    JSONExtractUInt(json, 'vocab_size'),
    JSONExtractFloat(json, 'rms_norm_eps'),
    JSONExtractFloat(json, 'rope_theta'),
    JSONExtractBool(json, 'tie_word_embeddings'),
    json
FROM url(qwen_asset('config.json'), 'RawBLOB', 'json String');

SELECT throwIf(
    count() != 1 OR countIf(
        hidden_size = 1024 AND num_hidden_layers = 28 AND num_attention_heads = 16
        AND num_key_value_heads = 8 AND head_dim = 128 AND intermediate_size = 3072
        AND vocab_size = 151936 AND rms_norm_eps = 1e-6 AND rope_theta = 1000000
        AND tie_word_embeddings = 1 AND NOT JSONExtractBool(raw_json, 'attention_bias')
        AND NOT JSONExtractBool(raw_json, 'use_sliding_window')
        AND JSONExtractString(raw_json, 'hidden_act') = 'silu'
        AND JSONExtractString(raw_json, 'torch_dtype') = 'bfloat16'
        AND JSONExtractUInt(raw_json, 'bos_token_id') = 151643
        AND JSONExtractUInt(raw_json, 'eos_token_id') = 151645
        AND JSONExtractUInt(raw_json, 'max_position_embeddings') = 40960
    ) != 1, 'Unexpected Qwen3-0.6B config')
FROM qwen3.model_config FORMAT Null;

-- Discover the optional index before trying to fetch it. For a sharded release
-- the index names the files and each file header supplies its own offsets.
TRUNCATE TABLE qwen3.safetensors_files;
INSERT INTO qwen3.safetensors_files
SELECT arrayJoin(arrayMap(entry -> JSONExtractString(entry, 'path'), JSONExtractArrayRaw(json)))
FROM url(concat('https://huggingface.co/api/models/Qwen/Qwen3-0.6B/tree/', qwen_revision()),
         'RawBLOB', 'json String');

SELECT throwIf(countIf(path IN ('model.safetensors', 'model.safetensors.index.json')) = 0,
               'No safetensors model in Hugging Face repository')
FROM qwen3.safetensors_files FORMAT Null;

TRUNCATE TABLE qwen3.safetensors_shards;
TRUNCATE TABLE qwen3.safetensors_headers;

SELECT if(countIf(path = 'model.safetensors.index.json') > 0,
    'INSERT INTO qwen3.safetensors_shards SELECT DISTINCT pair.2 FROM url(qwen_asset(''model.safetensors.index.json''), ''RawBLOB'', ''json String'') ARRAY JOIN JSONExtractKeysAndValues(json, ''weight_map'', ''String'') AS pair;',
    'INSERT INTO qwen3.safetensors_shards VALUES (''model.safetensors'');')
FROM qwen3.safetensors_files
INTO OUTFILE '/tmp/qwen3_fetch_shards.sql' TRUNCATE FORMAT TabSeparatedRaw;

-- The client runs these queries after it has fetched the preceding metadata.
SELECT $header_plan$
-- Generate constant url() calls from the shard names. Each statement fetches
-- the little-endian prefix, then emits a second statement for the JSON range.
SELECT throwIf(count() = 0 OR countIf(NOT match(path, '^[A-Za-z0-9_.-]+[.]safetensors$')) > 0,
               'Invalid safetensors shard names')
FROM qwen3.safetensors_shards FORMAT Null;

SELECT format(
    $prefix$SELECT format(
        'INSERT INTO qwen3.safetensors_headers SELECT {{}}, {{}}, blob FROM url(qwen_range_url({{}}, 8, {{}}), ''RawBLOB'', ''blob String'', headers(''Range''=''bytes=8-{{}}''));',
        concat(char(39), {0}, char(39)), toString(n), concat(char(39), {0}, char(39)), toString(7 + n), toString(7 + n)
    )
    FROM (
        SELECT if(length(blob) = 8, reinterpretAsUInt64(blob), 0) AS n
        FROM url(qwen_range_url({0}, 0, 7), 'RawBLOB', 'blob String', headers('Range'='bytes=0-7'))
    )
    WHERE NOT throwIf(n = 0 OR n > 16777216, 'Invalid safetensors header length')
    INTO OUTFILE '/tmp/qwen3_fetch_header.sql' APPEND FORMAT TabSeparatedRaw;$prefix$,
    concat(char(39), path, char(39))
)
FROM qwen3.safetensors_shards ORDER BY path
INTO OUTFILE '/tmp/qwen3_fetch_header_ranges.sql' TRUNCATE FORMAT TabSeparatedRaw;

SELECT 'SELECT 1 FORMAT Null;'
INTO OUTFILE '/tmp/qwen3_fetch_header.sql' TRUNCATE FORMAT TabSeparatedRaw;
$header_plan$
INTO OUTFILE '/tmp/qwen3_plan_headers.sql' TRUNCATE FORMAT TabSeparatedRaw;

SELECT $tensor_plan$
SELECT throwIf(
    count() != (SELECT count() FROM qwen3.safetensors_shards)
    OR countIf(length(header_json) != header_len OR NOT isValidJSON(header_json)) > 0,
    'Incomplete or invalid safetensors headers')
FROM qwen3.safetensors_headers FORMAT Null;

TRUNCATE TABLE qwen3.tensors_index;
INSERT INTO qwen3.tensors_index
SELECT
    k,
    JSONExtractString(v, 'dtype'),
    JSONExtract(v, 'shape', 'Array(UInt64)'),
    offsets[1],
    offsets[2],
    8 + header_len + offsets[1],
    7 + header_len + offsets[2],
    if(startsWith(k, 'model.layers.'), toUInt8(extract(k, '^model[.]layers[.]([0-9]+)[.]')), 255),
    multiIf(
        k = 'model.embed_tokens.weight', 'embed_tokens',
        k = 'model.norm.weight', 'final_norm',
        k = 'lm_head.weight', 'lm_head',
        endsWith(k, '.input_layernorm.weight'), 'attn_norm',
        endsWith(k, '.self_attn.q_norm.weight'), 'q_norm',
        endsWith(k, '.self_attn.k_norm.weight'), 'k_norm',
        endsWith(k, '.post_attention_layernorm.weight'), 'ffn_norm',
        endsWith(k, '.self_attn.q_proj.weight'), 'wq',
        endsWith(k, '.self_attn.k_proj.weight'), 'wk',
        endsWith(k, '.self_attn.v_proj.weight'), 'wv',
        endsWith(k, '.self_attn.o_proj.weight'), 'wo',
        endsWith(k, '.mlp.gate_proj.weight'), 'w_gate',
        endsWith(k, '.mlp.up_proj.weight'), 'w_up',
        endsWith(k, '.mlp.down_proj.weight'), 'w_down',
        'unknown'
    ),
    path
FROM (
    SELECT path, header_len, kv.1 AS k, kv.2 AS v,
           JSONExtract(kv.2, 'data_offsets', 'Array(UInt64)') AS offsets
    FROM qwen3.safetensors_headers
    ARRAY JOIN JSONExtractKeysAndValuesRaw(header_json) AS kv
)
WHERE k != '__metadata__';

SELECT throwIf(
    countIf(short_name = 'lm_head') > 1 OR countIf(short_name != 'lm_head') != 310
    OR uniqExact(layer, short_name) != count()
    OR countIf(dtype != 'BF16' OR end_offset <= begin_offset OR end_offset - begin_offset != 2 * arrayProduct(shape)
        OR (short_name IN ('embed_tokens', 'lm_head', 'final_norm') ? layer != 255 : layer >= 28)
        OR shape != multiIf(
            short_name IN ('embed_tokens', 'lm_head'), [151936, 1024],
            short_name IN ('final_norm', 'attn_norm', 'ffn_norm'), [1024],
            short_name IN ('q_norm', 'k_norm'), [128],
            short_name = 'wq', [2048, 1024],
            short_name IN ('wk', 'wv'), [1024, 1024],
            short_name = 'wo', [1024, 2048],
            short_name IN ('w_gate', 'w_up'), [3072, 1024],
            short_name = 'w_down', [1024, 3072],
            [])) > 0,
    'Tensor names, layout, dtype or shapes do not match Qwen3-0.6B')
FROM qwen3.tensors_index FORMAT Null;

-- One binary input record is one tensor row. Disable parallel download
-- and parsing so rowNumberInAllBlocks() follows file order.
WITH (SELECT count() FROM qwen3.weights_import WHERE revision = qwen_revision()) = 0
     OR (SELECT count() FROM qwen3.weights_raw) != 496113 AS needs_import
SELECT statement
FROM (
    SELECT 0 AS sort_group, '' AS sort_name, 0 AS row_start,
           'SELECT 1 FORMAT Null;' AS statement

    UNION ALL

    SELECT 1, '', 0, 'TRUNCATE TABLE qwen3.weights_import; TRUNCATE TABLE qwen3.weights_raw;'
    WHERE needs_import

    UNION ALL

    SELECT
        2,
        name,
        first_row,
        format(
            'INSERT INTO qwen3.weights_raw SELECT {0}, ''{1}'', toUInt32({2} + rowNumberInAllBlocks()), arrayMap(toFloat32, reinterpret(val, ''Array(BFloat16)'')) FROM url(qwen_range_url(''{3}'', {4}, {5}), ''RowBinary'', ''val FixedString({6})'', headers(''Range''=''bytes={4}-{5}'')) SETTINGS max_threads=1, max_download_threads=1, input_format_parallel_parsing=0, allow_suspicious_fixed_string_types=1;',
            toString(layer), short_name, toString(first_row), path,
            toString(abs_begin + first_row * row_bytes), toString(abs_begin + end_row * row_bytes - 1),
            toString(row_bytes)
        )
    FROM (
        SELECT *, if(length(shape) = 1, 1, shape[1]) AS n_rows,
               2 * shape[-1] AS row_bytes,
               chunk * 16384 AS first_row, least(first_row + 16384, n_rows) AS end_row
        FROM qwen3.tensors_index
        ARRAY JOIN range(intDiv(n_rows + 16383, 16384)) AS chunk
        WHERE short_name != 'lm_head' AND needs_import
    )

    UNION ALL

    SELECT
        3, name, 0,
        format(
            'SELECT throwIf(count() != 1 OR countIf(arrayMap(toFloat32, reinterpret(val, ''Array(BFloat16)'')) = (SELECT v FROM qwen3.weights_raw WHERE layer = 255 AND name = ''embed_tokens'' AND row = 0)) != 1, ''Tied lm_head row differs from embeddings'') FROM url(qwen_range_url(''{0}'', {1}, {2}), ''RowBinary'', ''val FixedString(2048)'', headers(''Range''=''bytes={1}-{2}'')) SETTINGS allow_suspicious_fixed_string_types=1 FORMAT Null;',
            path, toString(abs_begin), toString(abs_begin + 2047)
        )
    FROM qwen3.tensors_index
    WHERE short_name = 'lm_head' AND needs_import
)
ORDER BY sort_group, sort_name, row_start
INTO OUTFILE '/tmp/qwen3_fetch_weights.sql' TRUNCATE FORMAT TabSeparatedRaw;
$tensor_plan$
INTO OUTFILE '/tmp/qwen3_plan_weights.sql' TRUNCATE FORMAT TabSeparatedRaw;

-- Tokenizer

CREATE TABLE IF NOT EXISTS qwen3.tokenizer_assets (name String, json String)
ENGINE = MergeTree ORDER BY name;

CREATE TABLE IF NOT EXISTS qwen3.token_pieces (id UInt32, piece String)
ENGINE = MergeTree ORDER BY id;

CREATE TABLE IF NOT EXISTS qwen3.added_tokens (id UInt32, piece String, special Bool)
ENGINE = MergeTree ORDER BY id;

CREATE TABLE IF NOT EXISTS qwen3.bpe_merges (left_piece String, right_piece String, rank UInt32)
ENGINE = MergeTree ORDER BY (left_piece, right_piece);

CREATE TABLE IF NOT EXISTS qwen3.byte_map (byte UInt8, symbol String)
ENGINE = MergeTree ORDER BY byte;

TRUNCATE TABLE qwen3.tokenizer_assets;
INSERT INTO qwen3.tokenizer_assets
SELECT 'tokenizer', json FROM url(qwen_asset('tokenizer.json'), 'RawBLOB', 'json String')
UNION ALL
SELECT 'tokenizer_config', json FROM url(qwen_asset('tokenizer_config.json'), 'RawBLOB', 'json String');

SELECT throwIf(count() != 2 OR countIf(
    name = 'tokenizer' AND JSONExtractString(json, 'normalizer', 'type') = 'NFC'
    AND JSONExtractString(json, 'model', 'type') = 'BPE'
    AND NOT JSONExtractBool(json, 'model', 'ignore_merges')
) != 1 OR countIf(
    name = 'tokenizer_config' AND JSONExtractString(json, 'tokenizer_class') = 'Qwen2Tokenizer'
    AND JSONExtractString(json, 'eos_token') = '<|im_end|>'
    AND NOT JSONExtractBool(json, 'add_bos_token')
) != 1, 'Unexpected Qwen3 tokenizer configuration')
FROM qwen3.tokenizer_assets FORMAT Null;

TRUNCATE TABLE qwen3.added_tokens;
INSERT INTO qwen3.added_tokens
SELECT JSONExtractUInt(token, 'id'), JSONExtractString(token, 'content'), JSONExtractBool(token, 'special')
FROM qwen3.tokenizer_assets
ARRAY JOIN JSONExtractArrayRaw(json, 'added_tokens') AS token
WHERE name = 'tokenizer'
  AND NOT throwIf(
      JSONExtractBool(token, 'normalized') OR JSONExtractBool(token, 'single_word')
      OR JSONExtractBool(token, 'lstrip') OR JSONExtractBool(token, 'rstrip'),
      'Unsupported added-token matching rule');

TRUNCATE TABLE qwen3.token_pieces;
INSERT INTO qwen3.token_pieces
SELECT entry.2, entry.1
FROM qwen3.tokenizer_assets
ARRAY JOIN JSONExtractKeysAndValues(json, 'model', 'vocab', 'UInt32') AS entry
WHERE name = 'tokenizer'
UNION ALL
SELECT id, piece FROM qwen3.added_tokens;

TRUNCATE TABLE qwen3.bpe_merges;
INSERT INTO qwen3.bpe_merges
WITH JSONExtract(json, 'model', 'merges', 'Array(Array(String))') AS merges
SELECT pair[1], pair[2], position
FROM qwen3.tokenizer_assets
ARRAY JOIN merges AS pair, arrayEnumerate(merges) AS position
WHERE name = 'tokenizer';

TRUNCATE TABLE qwen3.byte_map;
INSERT INTO qwen3.byte_map
WITH arrayConcat(range(33, 127), range(161, 173), range(174, 256)) AS direct,
     if(has(direct, number), number, 256 + number - toUInt64(arrayCount(b -> b < number, direct))) AS cp
SELECT toUInt8(number),
       if(cp < 128, char(cp), char(192 + intDiv(cp, 64), 128 + cp % 64))
FROM numbers(256);

SELECT throwIf(
    count() != 151669 OR uniqExact(id) != count() OR uniqExact(piece) != count()
    OR min(id) != 0 OR max(id) != 151668
    OR (SELECT uniqExact(left_piece, right_piece) FROM qwen3.bpe_merges) !=
       (SELECT count() FROM qwen3.bpe_merges)
    OR (SELECT count() FROM qwen3.bpe_merges) = 0
    OR (SELECT uniqExact(symbol) FROM qwen3.byte_map) != 256
    OR (SELECT countIf(id = 151643 AND piece = '<|endoftext|>'
                       OR id = 151644 AND piece = '<|im_start|>'
                       OR id = 151645 AND piece = '<|im_end|>') FROM qwen3.added_tokens) != 3,
    'Invalid tokenizer tables')
FROM qwen3.token_pieces FORMAT Null;

CREATE DICTIONARY IF NOT EXISTS qwen3.piece_ids (
    piece String, id UInt32 DEFAULT 4294967295
)
PRIMARY KEY piece SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'token_pieces'))
LAYOUT(COMPLEX_KEY_HASHED()) LIFETIME(0);

CREATE DICTIONARY IF NOT EXISTS qwen3.id_pieces (
    id UInt64, piece String
)
PRIMARY KEY id SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'token_pieces'))
LAYOUT(FLAT()) LIFETIME(0);

CREATE DICTIONARY IF NOT EXISTS qwen3.merge_ranks (
    left_piece String, right_piece String, rank UInt32 DEFAULT 4294967295
)
PRIMARY KEY left_piece, right_piece SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'bpe_merges'))
LAYOUT(COMPLEX_KEY_HASHED()) LIFETIME(0);

CREATE DICTIONARY IF NOT EXISTS qwen3.byte_symbols (
    byte UInt64, symbol String
)
PRIMARY KEY byte SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'byte_map'))
LAYOUT(FLAT()) LIFETIME(0);

CREATE DICTIONARY IF NOT EXISTS qwen3.symbol_bytes (
    symbol String, byte UInt8
)
PRIMARY KEY symbol SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'byte_map'))
LAYOUT(COMPLEX_KEY_HASHED()) LIFETIME(0);

SYSTEM RELOAD DICTIONARY qwen3.piece_ids;
SYSTEM RELOAD DICTIONARY qwen3.id_pieces;
SYSTEM RELOAD DICTIONARY qwen3.merge_ranks;
SYSTEM RELOAD DICTIONARY qwen3.byte_symbols;
SYSTEM RELOAD DICTIONARY qwen3.symbol_bytes;

-- Qwen's Unicode whitespace class. RE2's built-in \s is ASCII.
CREATE OR REPLACE FUNCTION qwen_space_class AS () -> '\\p{Z}\\x09-\\x0D\\x{0085}';

-- First four non-whitespace alternatives plus the whitespace-through-newline
-- alternative, in tokenizer.json order. An empty match falls through.
CREATE OR REPLACE FUNCTION qwen_lex_prefix AS text -> extract(text, concat(
    '^(?:(?i:\\x27s|\\x27t|\\x27re|\\x27ve|\\x27m|\\x27ll|\\x27d)',
    '|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}',
    '| ?[^\\p{L}\\p{N}', qwen_space_class(), ']+[\\r\\n]*',
    '|[', qwen_space_class(), ']*[\\r\\n]+)'
));

-- W+(?!\S) takes the full trailing run, or leaves its last code point
-- for the next match. A single space before nonspace falls through to W+.
CREATE OR REPLACE FUNCTION qwen_lex_space AS (text, run) ->
    if(length(run) < length(text) AND lengthUTF8(run) > 1,
       substringUTF8(run, 1, greatest(toInt64(lengthUTF8(run)) - 1, 0)), run);

CREATE OR REPLACE FUNCTION qwen_lex AS text ->
    if(empty(qwen_lex_prefix(text)),
       qwen_lex_space(text, extract(text, concat('^[', qwen_space_class(), ']+'))),
       qwen_lex_prefix(text));

-- [byte] -> [GPT-2 byte symbol]. The empty array represents an empty input.
CREATE OR REPLACE FUNCTION qwen_encode_bytes AS text ->
    arrayMap(b -> dictGet('qwen3.byte_symbols', 'symbol', toUInt64(b)), reinterpret(text, 'Array(UInt8)'));

-- Find the leftmost adjacent pair with the smallest rank. Zero means no merge.
CREATE OR REPLACE FUNCTION qwen_best_rank_index AS ranks ->
    if(arrayMin(ranks) = 4294967295, toUInt32(0), toUInt32(indexOf(ranks, arrayMin(ranks))));

CREATE OR REPLACE FUNCTION qwen_merge_at AS (pieces, model_db) ->
    qwen_best_rank_index(arrayMap(
        (a, b) -> dictGet(concat(model_db, '.merge_ranks'), 'rank', (a, b)),
        arrayPopBack(pieces), arrayPopFront(pieces)));

CREATE OR REPLACE FUNCTION qwen_merge_pair AS (pieces, at) ->
    arrayConcat(arraySlice(pieces, 1, at - 1),
                [concat(pieces[at], pieces[at + 1])], arraySlice(pieces, at + 2));

CREATE OR REPLACE VIEW qwen3.llm_tokenize AS
WITH RECURSIVE
    {weight_db:String} AS model_db,
    if({chat:Bool},
       (SELECT concat(profile.chat_prefix, {text:String}, profile.chat_suffix)
        FROM qwen3.llm_model(model = model_db)), {text:String}) AS input,
    {added_pattern:String} AS added_pattern,
    splitByRegexp(added_pattern, input) AS segments,
    extractAll(input, added_pattern) AS added,
    arrayFlatten(arrayMap((seg, i) -> [(seg, toUInt8(0)), (added[i], toUInt8(1))],
                          segments, arrayEnumerate(segments))) AS ordered_segments,
    lex AS (
        SELECT segment, toUInt64(0) AS offset, normalizeUTF8NFC(entry.1) AS rest, '' AS piece
        FROM (SELECT ordered_segments AS entries WHERE NOT throwIf(NOT isValidUTF8(input), 'Prompt must be UTF-8'))
        ARRAY JOIN entries AS entry, arrayEnumerate(entries) AS segment
        WHERE entry.2 = 0 AND entry.1 != ''

        UNION ALL

        SELECT segment, offset + length(piece), substring(rest, length(part) + 1), part
        FROM (SELECT *, qwen_lex(rest) AS part FROM lex WHERE rest != '')
        WHERE NOT throwIf(part = '', 'Unable to pre-tokenize input')
    ),
    bpe AS (
        SELECT segment, offset, qwen_encode_bytes(piece) AS pieces, qwen_merge_at(pieces, model_db) AS at
        FROM lex WHERE piece != ''

        UNION ALL

        SELECT segment, offset, next_pieces, qwen_merge_at(next_pieces, model_db)
        FROM (SELECT *, qwen_merge_pair(pieces, at) AS next_pieces FROM bpe WHERE at != 0)
    ),
    complete AS (
        SELECT segment, offset, pieces FROM bpe WHERE at = 0

        UNION ALL

        SELECT segment, 0, [entry.1]
        FROM (SELECT ordered_segments AS entries)
        ARRAY JOIN entries AS entry, arrayEnumerate(entries) AS segment
        WHERE entry.2 = 1 AND entry.1 != ''
    )
SELECT row_number() OVER (ORDER BY segment, offset, subpos) AS pos,
       dictGet(concat(model_db, '.piece_ids'), 'id', (piece,)) AS id, piece
FROM complete
ARRAY JOIN pieces AS piece, arrayEnumerate(pieces) AS subpos
WHERE NOT throwIf(id = 4294967295, 'BPE produced a piece outside the vocabulary')
ORDER BY pos;

-- [id] -> bytes. Convert to UTF-8 after joining all pieces because a UTF-8
-- character can span multiple token boundaries.
CREATE OR REPLACE FUNCTION qwen_decode_piece AS piece -> reinterpret(
    arrayMap(symbol -> dictGet('qwen3.symbol_bytes', 'byte', (symbol,)), extractAll(piece, '(?s:.)')),
    'String');

CREATE OR REPLACE FUNCTION llm_decode AS (ids, model_db) ->
    toValidUTF8(arrayStringConcat(arrayMap(
        id -> qwen_decode_piece(dictGet(concat(model_db, '.id_pieces'), 'piece', toUInt64(id))), ids)));

-- Transformer and KV cache

-- m: [out][in], x: [in] -> [out]. Hugging Face stores Linear rows in this order.
-- Lambda parameters use distinct names because SQL UDFs expand syntactically.
CREATE OR REPLACE FUNCTION qwen_matvec AS (m, x) ->
    arrayMap(matrix_row -> arrayDotProduct(matrix_row, x), m);

-- m: [out][in], xs: [T][in] -> [T][out]. A fold keeps the matrix on one
-- input row. An outer arrayMap would replicate the captured matrix T times.
CREATE OR REPLACE FUNCTION qwen_project AS (m, xs) ->
    arrayFold((projected, project_input) -> arrayPushBack(projected, qwen_matvec(m, project_input)),
              xs, CAST([], 'Array(Array(Float32))'));

-- m: [out][in] of exact BF16 checkpoint values -> one byte string per row.
CREATE OR REPLACE FUNCTION qwen_pack_weights AS m ->
    arrayMap(matrix_row -> reinterpret(arrayMap(toBFloat16, matrix_row), 'String'), m);

-- packed: BF16 byte strings -> [out][width] of Float32.
CREATE OR REPLACE FUNCTION qwen_unpack_weights AS packed ->
    arrayMap(weight_row -> arrayMap(toFloat32, reinterpret(weight_row, 'Array(BFloat16)')), packed);

-- x, w: [D] -> [D], with a single reduction for the entire vector.
CREATE OR REPLACE FUNCTION qwen_rmsnorm AS (x, w, eps) ->
    arrayMap((norm_input, norm_weight, norm_scale) -> toFloat32(toFloat32(norm_input * norm_scale) * norm_weight), x, w,
        arrayWithConstant(length(x),
            toFloat32(1 / sqrt(toFloat64(arrayDotProduct(x, x)) / length(x) + eps))));

-- x: [heads * D], w: [D] -> [heads][D].
CREATE OR REPLACE FUNCTION qwen_rmsnorm_per_head AS (x, w, dim, eps) ->
    arrayMap(norm_head_index -> qwen_rmsnorm(arraySlice(x, 1 + norm_head_index * dim, dim), w, eps),
             range(intDiv(length(x), dim)));

-- x, cos_row, sin_row: [D] -> [D]. Pair dimension i with i + D/2.
CREATE OR REPLACE FUNCTION qwen_rope_apply AS (x, cos_row, sin_row) ->
    arrayMap((rope_input, rope_pair, cos_value, sin_value) ->
        toFloat32(toFloat32(rope_input * cos_value) + toFloat32(rope_pair * sin_value)),
        x, arrayConcat(arrayMap(rope_second -> -rope_second, arraySlice(x, intDiv(length(x), 2) + 1)),
                       arraySlice(x, 1, intDiv(length(x), 2))),
        cos_row, sin_row);

-- x: [T][heads * D], angles: [T] tuples of [D] -> [T][heads][D].
CREATE OR REPLACE FUNCTION qwen_norm_rotate AS (x, w, angles, dim, eps) ->
    arrayMap((rotate_token, rotate_angles) ->
        arrayMap(rotate_head -> qwen_rope_apply(rotate_head, rotate_angles.1, rotate_angles.2),
                 qwen_rmsnorm_per_head(rotate_token, w, dim, eps)), x, angles);

-- x: Float32 -> Float32.
CREATE OR REPLACE FUNCTION qwen_silu AS x -> toFloat32(x / (1 + exp(-x)));

-- gate, up: [intermediate] -> [intermediate].
CREATE OR REPLACE FUNCTION qwen_swiglu AS (gate, up) ->
    arrayMap((gate_value, up_value) -> toFloat32(qwen_silu(gate_value) * up_value), gate, up);

-- x: [N] unnormalized probabilities -> [N].
CREATE OR REPLACE FUNCTION qwen_normalize_prob AS x ->
    arrayMap((unnormalized_mass, total_mass) -> toFloat32(unnormalized_mass / total_mass),
             x, arrayWithConstant(length(x), toFloat32(arraySum(x))));

-- x: [N] logits -> [N].
CREATE OR REPLACE FUNCTION qwen_softmax AS x ->
    qwen_normalize_prob(arrayMap((score_value, max_value) -> toFloat32(exp(score_value - max_value)), x,
        arrayWithConstant(length(x), arrayMax(x))));

-- scores: [visible], value_dims: [D][T] -> [D].
CREATE OR REPLACE FUNCTION qwen_weighted_values AS (scores, value_dims) ->
    arrayMap(value_dim -> arrayDotProduct(arraySlice(value_dim, 1, length(scores)), scores), value_dims);

-- q: [N][D], keys: [T][D], values: [D][T] -> [N][D].
-- prior is the number of already cached tokens, so T = prior + N.
CREATE OR REPLACE FUNCTION qwen_attention_head AS (q, keys, values, prior, scale) ->
    arrayMap((query_vector, visible) -> qwen_weighted_values(
        qwen_softmax(arrayMap(key_vector -> toFloat32(arrayDotProduct(key_vector, query_vector) * scale),
                              arraySlice(keys, 1, prior + visible))),
        values),
        q, arrayEnumerate(q));

-- q_heads: [Q][N][D], k_heads and v_heads: [K][T][D] -> [Q][N][D].
CREATE OR REPLACE FUNCTION qwen_attention_by_head AS (q_heads, k_heads, v_heads, prior, group_size, scale) ->
    arrayMap((query_head, query_index) -> qwen_attention_head(query_head,
                 k_heads[intDiv(query_index - 1, group_size) + 1],
                 arrayTranspose(v_heads[intDiv(query_index - 1, group_size) + 1]), prior, scale),
             q_heads, arrayEnumerate(q_heads));

-- q: [N][Q][D], k and v: [T][K][D] -> [N][Q*D].
CREATE OR REPLACE FUNCTION qwen_attention_from AS (q, k, v, prior, group_size, scale) ->
    arrayMap(heads -> arrayFlatten(heads), arrayTranspose(
        qwen_attention_by_head(arrayTranspose(q), arrayTranspose(k), arrayTranspose(v), prior, group_size, scale)));

-- a, b: [T][D] -> [T][D].
CREATE OR REPLACE FUNCTION qwen_residual AS (a, b) ->
    arrayMap((residual_token, update_token) ->
        arrayMap((residual_value, update_value) -> toFloat32(residual_value + update_value), residual_token, update_token), a, b);

-- KV history: [T][K] of Float32 byte strings -> [T][K][D].
CREATE OR REPLACE FUNCTION qwen_unpack_kv AS packed ->
    arrayMap(cached_token -> arrayMap(cached_head -> reinterpret(cached_head, 'Array(Float32)'), cached_token), packed);

-- kv: [T][K][D] -> [T][K] of Float32 byte strings.
CREATE OR REPLACE FUNCTION qwen_pack_kv AS kv ->
    arrayMap(cache_token -> arrayMap(cache_head -> reinterpret(cache_head, 'String'), cache_token), kv);

CREATE OR REPLACE FUNCTION llm_empty_kv AS () ->
    ([]::Array(Array(String)), []::Array(Array(String)));

-- q: [N][Q][D], k and v: [N][K][D], history: (packed keys, packed values).
-- Returns attention [N][Q*D] and the extended Float32 KV history.
CREATE OR REPLACE FUNCTION qwen_append_kv AS (q, k, v, history, group_size, scale) ->
    (qwen_attention_from(q, arrayConcat(qwen_unpack_kv(history.1), k),
         arrayConcat(qwen_unpack_kv(history.2), v), length(history.1), group_size, scale),
     (arrayConcat(history.1, qwen_pack_kv(k)), arrayConcat(history.2, qwen_pack_kv(v))));

-- h, normalized: [N][width]; angles: [N] of ([D], [D]).
CREATE OR REPLACE FUNCTION qwen_attention_block AS (h, normalized, angles, wq, wk, wv, wo, qn, kn, history, geom) ->
    arrayMap(attention_with_cache ->
        (qwen_residual(h, qwen_project(wo, attention_with_cache.1)), attention_with_cache.2),
        [qwen_append_kv(
            qwen_norm_rotate(qwen_project(wq, normalized), qn, angles, tupleElement(geom, 'head_dim'), tupleElement(geom, 'rms_eps')),
            qwen_norm_rotate(qwen_project(wk, normalized), kn, angles, tupleElement(geom, 'head_dim'), tupleElement(geom, 'rms_eps')),
            arrayMap(value_token -> arrayMap(value_head ->
                     arraySlice(value_token, 1 + value_head * tupleElement(geom, 'head_dim'), tupleElement(geom, 'head_dim')), range(tupleElement(geom, 'kv_heads'))),
                     qwen_project(wv, normalized)),
            history,
            intDiv(tupleElement(geom, 'query_heads'), tupleElement(geom, 'kv_heads')), 1 / sqrt(tupleElement(geom, 'head_dim')))])[1];

-- h, normalized: [T][width] -> [T][width].
CREATE OR REPLACE FUNCTION qwen_ffn_block AS (h, normalized, wg, wu, wd) ->
    qwen_residual(h, qwen_project(wd,
        arrayMap((gate_token, up_token) -> qwen_swiglu(gate_token, up_token),
                 qwen_project(wg, normalized), qwen_project(wu, normalized))));

-- h: [T][width]; a norm is reused across every position in the sequence.
CREATE OR REPLACE FUNCTION qwen_apply_ffn AS (h, norm, wg, wu, wd, eps) ->
    qwen_ffn_block(h, arrayMap(ffn_input -> qwen_rmsnorm(ffn_input, norm, eps), h), wg, wu, wd);

-- h: [N][width] -> ([N][width], updated KV bytes).
-- The singleton array gives each projection and residual a single evaluation.
CREATE OR REPLACE FUNCTION qwen_layer_cached AS (h, angles, history, geom, an, qn, kn, fn, wq, wk, wv, wo, wg, wu, wd) ->
    arrayMap(attention_residual ->
        (qwen_apply_ffn(attention_residual.1, fn, wg, wu, wd, tupleElement(geom, 'rms_eps')), attention_residual.2),
        [qwen_attention_block(h, arrayMap(attention_input -> qwen_rmsnorm(attention_input, an, tupleElement(geom, 'rms_eps')), h),
                             angles, wq, wk, wv, wo, qn, kn, history, geom)])[1];

-- h: [N][width]; bq..bd are matrices packed as BF16 rows.
CREATE OR REPLACE FUNCTION qwen_layer_packed AS (h, angles, history, geom, an, qn, kn, fn, bq, bk, bv, bo, bg, bu, bd) ->
    arrayMap(layer_geometry -> qwen_layer_cached(h, angles, history, layer_geometry, an, qn, kn, fn,
        qwen_unpack_weights(bq), qwen_unpack_weights(bk), qwen_unpack_weights(bv), qwen_unpack_weights(bo),
        qwen_unpack_weights(bg), qwen_unpack_weights(bu), qwen_unpack_weights(bd)), [geom])[1];

-- Weight dictionaries

-- A FLAT dictionary keeps each matrix as packed BF16 rows. A lookup
-- expands only the current layer into SIMD-friendly Float32 arrays.
DROP DICTIONARY IF EXISTS qwen3.layer_weights;
DROP DICTIONARY IF EXISTS qwen3.head_weights;
CREATE DICTIONARY IF NOT EXISTS qwen3.layer_rows (
    l UInt64,
    attn_norm Array(Float32),
    q_norm Array(Float32),
    k_norm Array(Float32),
    ffn_norm Array(Float32),
    wq Array(String),
    wk Array(String),
    wv Array(String),
    wo Array(String),
    w_gate Array(String),
    w_up Array(String),
    w_down Array(String)
)
PRIMARY KEY l SOURCE(CLICKHOUSE(QUERY '
    SELECT l, attn_norm, q_norm, k_norm, ffn_norm,
           qwen_pack_weights(wq) AS wq, qwen_pack_weights(wk) AS wk, qwen_pack_weights(wv) AS wv,
           qwen_pack_weights(wo) AS wo, qwen_pack_weights(w_gate) AS w_gate, qwen_pack_weights(w_up) AS w_up,
           qwen_pack_weights(w_down) AS w_down
    FROM qwen3.layers SETTINGS max_threads = 2, max_block_size = 1
'))
LAYOUT(FLAT()) LIFETIME(0);

CREATE DICTIONARY IF NOT EXISTS qwen3.embeddings (
    id UInt64, emb Array(Float32)
)
PRIMARY KEY id SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'vocab'))
LAYOUT(DIRECT());

CREATE DICTIONARY IF NOT EXISTS qwen3.rope_lookup (
    pos UInt64, cos Array(Float32), sin Array(Float32)
)
PRIMARY KEY pos SOURCE(CLICKHOUSE(DB 'qwen3' TABLE 'rope'))
LAYOUT(DIRECT());

CREATE DICTIONARY IF NOT EXISTS qwen3.head_rows (chunk_id UInt64, packed Array(String))
PRIMARY KEY chunk_id SOURCE(CLICKHOUSE(QUERY '
    SELECT chunk_id, qwen_pack_weights(embs) AS packed
    FROM qwen3.vocab_chunks SETTINGS max_threads = 2, max_block_size = 1
'))
LAYOUT(FLAT()) LIFETIME(0);

-- ids: [T] -> [T][width]; angles: [T] of ([D], [D]).
CREATE OR REPLACE FUNCTION llm_embed AS (ids, model_db) ->
    arrayMap(id -> dictGet(concat(model_db, '.embeddings'), 'emb', toUInt64(id)), ids);

CREATE OR REPLACE FUNCTION llm_angles AS (count, model_db) ->
    arrayMap(pos -> dictGet(concat(model_db, '.rope_lookup'), ('cos', 'sin'), toUInt64(pos)), range(count));

-- Generation

-- logits: the next contiguous block of vocabulary IDs. Choose the smallest
-- ID on a tie, both within each block and across blocks.
CREATE OR REPLACE FUNCTION qwen_chunk_best AS (chunk, logits) ->
    (arrayMax(logits), -toInt64(chunk * 2048 + indexOf(logits, arrayMax(logits)) - 1));

-- x: [width] -> (logit, negative token ID). Keep one decoded block at a time.
CREATE OR REPLACE FUNCTION llm_greedy_head AS (x, vocab_size, model_db) ->
    arrayFold((leader, block_number) -> greatest(leader, qwen_chunk_best(block_number,
        qwen_matvec(qwen_unpack_weights(dictGet(concat(model_db, '.head_rows'), 'packed', block_number)), x))),
        range(intDiv(toUInt64(vocab_size) + 2047, 2048)), (toFloat32(-inf), toInt64(0)));

-- Prefill sends the entire prompt through each layer. Decode sends just the
-- new token, using query-local Float32 K/V collected during earlier passes.
-- hidden: [N][width], histories: one (packed keys, packed values) pair per layer.
CREATE OR REPLACE VIEW qwen3.llm_generate_ids AS
WITH RECURSIVE
    {model:String} AS model_db,
    assumeNotNull((SELECT profile FROM qwen3.llm_model(model = model_db))) AS cfg,
    {ids:Array(UInt32)} AS input_ids,
    if(empty(input_ids), [cfg.bos], input_ids) AS prompt_ids,
    {max_tokens:UInt32} AS token_budget,
    llm_angles(least(length(prompt_ids) + token_budget, cfg.context_size), model_db) AS angles,
    now64(6) AS started_at,
    states AS (
        SELECT toUInt16(0) AS layer, toUInt32(0) AS step, prompt_ids AS ids,
               llm_embed(prompt_ids, model_db) AS hidden, arrayWithConstant(cfg.layers, llm_empty_kv()) AS histories,
               started_at AS emitted_at, token_budget = 0 AS done
        WHERE NOT throwIf(length(prompt_ids) + token_budget > cfg.context_size
            OR arrayExists(input_id -> input_id >= cfg.vocab_size, prompt_ids) OR token_budget > 64
            OR (toUInt64(cfg.layers) + 1) * token_budget >= toUInt64(getSetting('max_recursive_cte_evaluation_depth')),
            'Invalid token IDs, context length or generation budget for this model (maximum 64 tokens and the configured recursion depth)')

        UNION ALL

        SELECT
            toUInt16(if(emitted, 0, current_layer + 1)),
            toUInt32(current_step + emitted),
            if(emitted, arrayPushBack(old_ids, next_id), old_ids),
            if(emitted, if(stopped, []::Array(Array(Float32)), llm_embed([next_id], model_db)), result.1),
            if(emitted, old_histories, arrayConcat(arraySlice(old_histories, 1, current_layer),
                [result.2], arraySlice(old_histories, current_layer + 2))),
            if(emitted, scored_at, previous_emission),
            stopped
        FROM (
            SELECT *, current_layer = cfg.layers AS emitted, toUInt32(-best.2) AS next_id,
                   emitted AND (current_step + 1 >= token_budget OR has(cfg.eos, next_id)) AS stopped
            FROM (
                SELECT s.layer AS current_layer, s.step AS current_step, any(s.ids) AS old_ids,
                       any(s.histories) AS old_histories,
                       any(s.emitted_at) AS previous_emission, max(nowInBlock64(6)) AS scored_at,
                       any(if(s.layer < cfg.layers,
                            qwen_layer_packed(s.hidden,
                                       arraySlice(angles, length(s.ids) - length(s.hidden) + 1, length(s.hidden)),
                                       s.histories[s.layer + 1], cfg.geometry,
                                       w.attn_norm, w.q_norm, w.k_norm, w.ffn_norm,
                                       w.wq, w.wk, w.wv, w.wo, w.w_gate, w.w_up, w.w_down),
                            (s.hidden, llm_empty_kv()))) AS result,
                       any(if(s.layer = cfg.layers,
                            llm_greedy_head(qwen_rmsnorm(s.hidden[-1], cfg.final_norm, cfg.geometry.rms_eps),
                                            cfg.vocab_size, model_db),
                            (toFloat32(0), toInt64(0)))) AS best
                FROM (SELECT * FROM states WHERE NOT done) AS s
                LEFT ANY JOIN {model:Identifier}.layer_rows AS w ON toUInt64(s.layer) = w.l
                GROUP BY s.layer, s.step
            )
        )
    )
SELECT llm_decode(arraySlice(ids, length(prompt_ids) + 1,
                      step - toUInt32(step > 0 AND has(cfg.eos, ids[-1]))), model_db) AS completion,
       toUInt64(step) AS tokens,
       round(dateDiff('microsecond', started_at, emitted_at) / 1000000, 3) AS elapsed_s
FROM states
WHERE layer = 0 AND done
SETTINGS join_algorithm = 'direct', short_circuit_function_evaluation = 'force_enable';

-- Plain completion tokenizes the input unchanged. The chat wrapper uses
-- the prefix and generation suffix from the selected model's profile.
CREATE OR REPLACE VIEW qwen3.llm_generate_result AS
WITH
    {model:String} AS model_db,
    (SELECT assumeNotNull(profile.added_pattern) FROM qwen3.llm_model(model = model_db)) AS pattern,
    (SELECT arrayMap(pair -> pair.2, arraySort(groupArray((pos, id))))
     FROM qwen3.llm_tokenize(text = {prompt:String}, weight_db = model_db, added_pattern = pattern, chat = {chat:Bool})) AS ids
SELECT * FROM qwen3.llm_generate_ids(
    model = model_db, ids = ids, max_tokens = {max_tokens:UInt32});

CREATE OR REPLACE VIEW qwen3.llm_generate AS
SELECT * FROM qwen3.llm_generate_result(model = {model:String}, prompt = {prompt:String},
                                      max_tokens = {max_tokens:UInt32}, chat = false);

CREATE OR REPLACE VIEW qwen3.llm_chat AS
SELECT * FROM qwen3.llm_generate_result(model = {model:String}, prompt = {prompt:String},
                                      max_tokens = {max_tokens:UInt32}, chat = true);

DROP VIEW IF EXISTS qwen3.qwen3_generate;
DROP VIEW IF EXISTS qwen3.qwen3_chat;
DROP VIEW IF EXISTS qwen3.qwen3_generate_mode;
DROP VIEW IF EXISTS qwen3.generate_ids;
DROP VIEW IF EXISTS qwen3.llm_generate_trace;
DROP VIEW IF EXISTS qwen3.next_token;
DROP VIEW IF EXISTS qwen3.forward_layers;
DROP VIEW IF EXISTS qwen3.llm_forward_layers;
DROP VIEW IF EXISTS qwen3.tokenize;
DROP VIEW IF EXISTS qwen3.detokenize;
DROP FUNCTION IF EXISTS qwen_decode;
DROP FUNCTION IF EXISTS qwen_attention;

-- Finalize the model after downloading its weights

SELECT $finalize_model$
-- Validate the complete row range and every row width before packing.
SELECT throwIf(
    count() != 310 OR countIf(actual_rows != expected_rows OR distinct_rows != expected_rows
        OR first_row != 0 OR last_row + 1 != expected_rows
        OR width_min != expected_width OR width_max != expected_width OR bad_rows != 0) > 0,
    'Incomplete, malformed or non-finite tensor rows')
FROM (
    SELECT layer, name AS short_name, count() AS actual_rows,
           uniqExact(row) AS distinct_rows, min(row) AS first_row, max(row) AS last_row,
           min(length(v)) AS width_min, max(length(v)) AS width_max,
           countIf(arrayExists(x -> NOT isFinite(x), v)) AS bad_rows
    FROM qwen3.weights_raw GROUP BY layer, name
) AS actual
LEFT JOIN (
    SELECT layer, short_name, if(length(shape) = 1, 1, shape[1]) AS expected_rows,
           shape[-1] AS expected_width
    FROM qwen3.tensors_index WHERE short_name != 'lm_head'
) AS expected USING (layer, short_name)
FORMAT Null;

INSERT INTO qwen3.weights_import
SELECT qwen_revision()
WHERE (SELECT count() FROM qwen3.weights_import WHERE revision = qwen_revision()) = 0;

-- Pack the layers in key order to bound import memory. Sort each matrix by row.
TRUNCATE TABLE IF EXISTS qwen3.layers;
INSERT INTO qwen3.layers
SELECT
    layer AS l,
    anyIf(v, name = 'attn_norm') AS attn_norm,
    anyIf(v, name = 'q_norm') AS q_norm,
    anyIf(v, name = 'k_norm') AS k_norm,
    anyIf(v, name = 'ffn_norm') AS ffn_norm,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'wq'))) AS wq,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'wk'))) AS wk,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'wv'))) AS wv,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'wo'))) AS wo,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'w_gate'))) AS w_gate,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'w_up'))) AS w_up,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArrayIf((row, v), name = 'w_down'))) AS w_down
FROM qwen3.weights_raw
WHERE layer < 28
GROUP BY layer
SETTINGS optimize_aggregation_in_order = 1, max_threads = 1;

-- Final norm weight
TRUNCATE TABLE IF EXISTS qwen3.final_norm;
INSERT INTO qwen3.final_norm
SELECT 1 AS id, v AS w
FROM qwen3.weights_raw
WHERE layer = 255 AND name = 'final_norm';

-- Precompute RoPE cos/sin table for all configured positions.
-- HF rotate_half layout: cos[i] = cos(pos / 1e6^(2*(i%64)/128)), sin[i] = sin(...)
TRUNCATE TABLE IF EXISTS qwen3.rope;
INSERT INTO qwen3.rope
SELECT
    toUInt32(number) AS pos,
    arrayMap(i -> toFloat32(cos(number / pow(1000000.0, (2.0 * (i % 64)) / 128.0))), range(128)) AS cos,
    arrayMap(i -> toFloat32(sin(number / pow(1000000.0, (2.0 * (i % 64)) / 128.0))), range(128)) AS sin
FROM numbers(40960);

-- Keep embeddings keyed by token ID. The tokenizer owns the piece strings.
TRUNCATE TABLE IF EXISTS qwen3.vocab;
INSERT INTO qwen3.vocab (id, emb)
SELECT
    row AS id,
    v AS emb
FROM qwen3.weights_raw
WHERE layer = 255 AND name = 'embed_tokens';

-- Build chunked vocab table (2048 rows/chunk -> 75 chunks) for parallel lm_head matvec
TRUNCATE TABLE IF EXISTS qwen3.vocab_chunks;
INSERT INTO qwen3.vocab_chunks
SELECT
    toUInt16(intDiv(id, 2048)) AS chunk_id,
    arrayMap(x -> x.1, arraySort(x -> x.1, groupArray((id, emb)))) AS ids,
    arrayMap(x -> x.2, arraySort(x -> x.1, groupArray((id, emb)))) AS embs
FROM qwen3.vocab
GROUP BY chunk_id
ORDER BY chunk_id;

-- Check the packed tables before making them available to inference.
SELECT
    throwIf((SELECT count() FROM qwen3.layers) != 28, 'layers count != 28') +
    throwIf((SELECT count() FROM qwen3.final_norm) != 1, 'final_norm count != 1') +
    throwIf((SELECT count() FROM qwen3.vocab) != 151936, 'vocab count != 151936') +
    throwIf((SELECT count() FROM qwen3.rope) != 40960, 'rope count != 40960') +
    throwIf(
        (SELECT countIf(
            length(attn_norm) != 1024 OR length(q_norm) != 128 OR length(k_norm) != 128 OR length(ffn_norm) != 1024
            OR length(wq) != 2048 OR length(wk) != 1024 OR length(wv) != 1024 OR length(wo) != 1024
            OR length(w_gate) != 3072 OR length(w_up) != 3072 OR length(w_down) != 1024
            OR length(wq[1]) != 1024 OR length(wo[1]) != 2048 OR length(w_down[1]) != 3072
        ) FROM qwen3.layers) != 0,
        'Layer shape mismatch'
    ) AS sanity_ok
FORMAT Null;

-- Print summary & sample norms
SELECT
    (SELECT count() FROM qwen3.layers) AS n_layers,
    (SELECT count() FROM qwen3.vocab) AS n_vocab,
    (SELECT round(sqrt(arraySum(x -> x * x, w)), 4) FROM qwen3.final_norm) AS final_norm_l2,
    (SELECT round(sqrt(arraySum(x -> x * x, emb)), 4) FROM qwen3.vocab WHERE id = 0) AS tok0_l2,
    (SELECT round(sqrt(arraySum(x -> x * x, attn_norm)), 4) FROM qwen3.layers WHERE l = 0) AS l0_attn_norm_l2;

SYSTEM RELOAD DICTIONARY qwen3.layer_rows;
SYSTEM RELOAD DICTIONARY qwen3.embeddings;
SYSTEM RELOAD DICTIONARY qwen3.rope_lookup;
SYSTEM RELOAD DICTIONARY qwen3.head_rows;

-- The Qwen loader is a model adapter. Inference reads the registered profile.
INSERT INTO qwen3.llm_models
SELECT 'qwen3',
       ((config.hidden_size, config.intermediate_size, config.head_dim,
                  config.num_attention_heads, config.num_key_value_heads, config.rms_norm_eps),
        toUInt16(config.num_hidden_layers), config.vocab_size,
        toUInt32(JSONExtractUInt(config.raw_json, 'max_position_embeddings')),
        toUInt32(JSONExtractUInt(config.raw_json, 'bos_token_id')), generation.stop_ids, ln.w,
        (SELECT arrayStringConcat(groupArray(regexpQuoteMeta(piece)), '|') FROM qwen3.added_tokens),
        '<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
FROM qwen3.model_config AS config
CROSS JOIN qwen3.final_norm AS ln
CROSS JOIN (
    SELECT JSONExtract(json, 'eos_token_id', 'Array(UInt32)') AS stop_ids
    FROM url(qwen_asset('generation_config.json'), 'RawBLOB', 'json String')
) AS generation
WHERE NOT throwIf(arraySort(generation.stop_ids) != [151643, 151645],
                  'Unexpected Qwen3 generation stop IDs');
$finalize_model$
INTO OUTFILE '/tmp/qwen3_finalize_model.sql' TRUNCATE FORMAT TabSeparatedRaw;
