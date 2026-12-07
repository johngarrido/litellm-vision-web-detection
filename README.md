# Google Cloud Vision Web Detection — LiteLLM `CustomLLM`

Integração in-process do recurso **Web Detection** da Google Cloud Vision API (`POST /v1/images:annotate`) como um `CustomLLM` no **LiteLLM Proxy** (`custom_provider_map`), pronta para ser plugada em um gateway existente (ex.: **GenPlat**) **sem rebuild de imagem Docker**.

Herdando nativamente do LiteLLM Proxy: Virtual Keys, RBAC, rate limits, budgets e tracking de custo (`1 prompt_token = 1 imagem = $0.0035`).

---

## Principais garantias arquiteturais

- **Zero rebuild de container:** não usa o SDK `google-cloud-vision` (sem `grpcio`/`protobuf` extras). Usa apenas Python stdlib + `httpx` e `google-auth`, já pré-instalados na imagem oficial do LiteLLM.
- **Seguro para gateway multi-tenant (100% async):**
  - Refresh de token GCP via `asyncio.to_thread` com single-flight `asyncio.Lock` e buffer de 5 min (nunca bloqueia o event loop; drift `< 50 ms` validado em teste).
  - Pool singleton `httpx.AsyncClient` com limites e timeouts explícitos + bulkhead `asyncio.Semaphore` com fail-fast (`429`).
- **AppSec fechado por padrão:** base64-only (`jpeg`, `png`, `webp`, `gif`), validação de tamanho **pré-decode** (`413`), verificação de magic bytes (`400`), `http(s)://` e `gs://` bloqueados por padrão (anti-SSRF / anti-confused-deputy), logs sanitizados (nunca loga base64, tokens ou API keys).
- **Zero acoplamento frágil ao LiteLLM:** zero `litellm_params` customizados (toda config vai em env vars `VISION_*`), namespace isolado (`gcp-vision-web/web-detection-v1`, anti-shadowing) e suíte de contract tests para gate de upgrade.

---

## Estrutura mínima

```text
litellm-vision-web-detection/
├── custom_handlers/
│   ├── __init__.py
│   └── vision_web_detection.py   # Único código necessário no runtime do Proxy
├── config/
│   └── config.yaml               # Trecho model_list + custom_provider_map
├── scripts/
│   └── verify_stock_image.sh     # Prova execução na imagem stock sem rebuild
├── tests/
│   ├── conftest.py
│   ├── test_unit_handler.py      # Validação, AppSec, REST mapping, erros, auth lock
│   ├── test_event_loop_safety.py # Watchdog event-loop (<50ms), bulkhead, pool reuse
│   ├── test_litellm_contract.py  # Anti-shadowing, acompletion, cost tracking, loader
│   ├── test_proxy_integration.py # Proxy HTTP real (/v1/chat/completions)
│   └── test_e2e_gcp.py           # E2E opt-in contra a Vision API real
├── .env.example
└── pyproject.toml                # Dependências apenas de dev/test
```

---

## Como plugar no LiteLLM Proxy (GenPlat)

### 1. Montar o handler como ConfigMap / Volume read-only

Monte `custom_handlers/` na imagem oficial stock do LiteLLM (sem alterar `Dockerfile`):

- Opção A: montar em `/app/extensions/custom_handlers` (`:ro`) e definir `PYTHONPATH=/app:/app/extensions`.
- Opção B: montar diretamente em `/app/custom_handlers` (`:ro`, ao lado de `/app/config.yaml`).

### 2. Adicionar ao `config.yaml` do LiteLLM

Copie os blocos de [config/config.yaml](config/config.yaml):

```yaml
model_list:
  - model_name: "gcp-vision-web-detection"
    litellm_params:
      model: "gcp-vision-web/web-detection-v1"
    model_info:
      # 1 prompt_token = 1 imagem. Web Detection padrão: $3.50 / 1.000 unidades = $0.0035/imagem
      input_cost_per_token: 0.0035
      output_cost_per_token: 0.0
      supports_vision: true
      mode: "chat"

litellm_settings:
  custom_provider_map:
    - provider: "gcp-vision-web"
      custom_handler: "custom_handlers.vision_web_detection.vision_web_handler"
```

### 3. Configurar autenticação GCP (Produção)

O usuário final acessa apenas o LiteLLM Gateway usando sua Virtual Key (sem impersonation). Para o gateway chamar a Cloud Vision API, escolha uma das opções:

- **Opção A — API Key (mais simples):** crie uma API Key no GCP restrita à **Cloud Vision API** e defina `VISION_API_KEY` no ambiente do LiteLLM.
- **Opção B — Service Account dedicada (ADC / Workload Identity):** anexe uma SA dedicada ao pod do LiteLLM com `roles/serviceusage.serviceUsageConsumer` (e zero permissão em buckets GCS). Não é necessário definir nenhuma variável de auth (`adc` é o padrão).

### 4. Variáveis de ambiente (`VISION_*`)

Na prática, basta definir `VISION_API_KEY` (ou nada, se usar ADC via SA dedicada):

| Variável | Obrigatória | Default | Descrição |
| :--- | :---: | :--- | :--- |
| `VISION_API_KEY` | Se usar API Key | — | Chave restrita à Cloud Vision API (`X-goog-api-key`). Se definida, ativa o modo `api_key` automaticamente. |
| `VISION_AUTH_MODE` | Não | `api_key` (se houver chave) ou `adc` | Força `adc` (SA dedicada) ou `api_key` |
| `VISION_QUOTA_PROJECT` | Não | — | Project ID enviado em `X-Goog-User-Project` |
| `VISION_MAX_RESULTS` | Não | `10` | Limite por categoria na Vision API (`1`–`50`) |
| `VISION_MAX_IMAGE_BYTES` | Não | `10485760` | Limite da imagem decodificada (10 MiB; validado pré-decode) |
| `VISION_TIMEOUT_SEC` | Não | `15.0` | Timeout de leitura HTTP upstream (segundos) |

Demais proteções e limites (`VISION_MAX_CONCURRENCY=20`, `VISION_QUEUE_TIMEOUT_SEC=2.0`, `VISION_MAX_CONNECTIONS=30`, `VISION_API_BASE=https://vision.googleapis.com`, e bloqueio de `http(s)://` / `gs://`) já possuem defaults seguros e não precisam ser configurados.

---

## Contrato da API (`/v1/chat/completions`)

### Request

```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_VIRTUAL_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gcp-vision-web-detection",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/jpeg;base64,<BASE64_DA_IMAGEM>"
            }
          }
        ]
      }
    ]
  }'
```

- Exatamente **1 imagem** por request (`>1` ou `0` retorna `400`).
- `stream: true` retorna `400`.

### Response

`choices[0].message.content` retorna JSON compacto com:
`best_guess_labels`, `web_entities`, `full_matching_images`, `partial_matching_images`, `pages_with_matching_images` e `visually_similar_images`, com `usage: {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}`.

---

## Testes e Gate de Upgrade do LiteLLM

Pré-requisitos locais para testes: Python `>=3.11` e [`uv`](https://docs.astral.sh/uv/) (mais Docker para o script de imagem stock).

```bash
# Instalar dependências de teste
uv sync

# Rodar toda a suíte (unitários, event-loop safety, contrato LiteLLM e integração com Proxy real)
uv run pytest -v

# Provar execução na imagem oficial stock sem rebuild (volumes :ro)
./scripts/verify_stock_image.sh

# Opcional: E2E contra a Vision API real no GCP
RUN_GCP_E2E=1 E2E_IMAGE_PATH=/caminho/imagem.jpg \
  uv run pytest tests/test_e2e_gcp.py
```

### Gate antes de atualizar a versão pinada do LiteLLM

Antes de promover qualquer nova tag da imagem do LiteLLM no GenPlat:

```bash
uv run pytest tests/test_litellm_contract.py tests/test_proxy_integration.py
LITELLM_IMAGE=ghcr.io/berriai/litellm:<NOVA_TAG> ./scripts/verify_stock_image.sh
```

Bloqueie o upgrade se qualquer contrato de roteamento (`get_llm_provider`), carregamento (`get_instance_fn`), propagação de erro ou cálculo de custo (`0.0035`) quebrar.
