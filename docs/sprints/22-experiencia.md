# Sprint 22 — Motion Lab Experience (produto, não painel)

Integração na branch `sprint-22`, a partir de `sprint-21` (PRs #21, #22 e #23 ainda
abertos, todos empilhados). Contrato: `docs/sprints/22-experience.contract.json`.
Workers: **só Codex**.

## Por que

O Victor avaliou o produto atual como "muito ruim no frontend e na entrega".
Os problemas apontados foram três:

- parece um painel técnico;
- não faz nada útil;
- a detecção é fraca, porque só os braços são enviados e há poucos gestos.

O público é uma **experiência interativa** (museu, evento, loja): o visitante
chega, se mexe, e algo bonito responde. O nível visual esperado é
**premium**: tela cheia, a câmera como protagonista, animação e feedback de
gesto, poucos controles e o debug escondido. A stack pode mudar.

## Visão do produto

Abrir `http://127.0.0.1:8000/` mostra, em tela cheia:

1. **Modo atração** (`no_body`): a imagem escurecida e um convite animado,
   "Aproxime-se". Ele usa o `guidance` do S19 e nunca diz "parado".
2. **Entrada**: quando o corpo é detectado, o corpo inteiro aparece estilizado
   (linhas suaves com brilho, não o esqueleto de debug). Uma dica curta de
   calibração aparece só quando é útil.
3. **Cenas**: o visitante troca de cena com `swipe_left`/`swipe_right`.
   - **Aurora**: partículas saem das mãos; a cor varia com a velocidade.
     Levantar os dois braços (`both_arms_up`) dispara uma explosão.
   - **Pinte no ar**: as mãos deixam traços luminosos que somem devagar.
     Bater palmas (`clap`) limpa a tela.
   - **Luz**: uma sala/luminária virtual que acende com a altura dos braços.
     `wave` faz um "olá" animado.
4. **Feedback de gesto**: todo gesto reconhecido mostra um ícone curto e uma
   animação no ponto do corpo correspondente. O visitante entende que foi
   entendido.
5. **Studio/debug** fica em `/studio` (a UI atual, intacta). Na experiência,
   uma tecla escondida (`D`) mostra um overlay mínimo de fps e estado.

Privacidade continua lei: nada é gravado, tudo roda local, rosto desligado.

## Arquitetura

- **Backend** (Python, já existe): ganha `frame.body` (33 pontos, sem rosto
  detalhado), novos gestos por regra e `hello.body_connections`. O contrato
  antigo fica intacto (`landmarks` dos braços, `gestures` etc.).
- **Experience** (novo, `experience/`): Vite + React + TypeScript. Visual numa
  **única** canvas WebGL (PixiJS v8). O React cuida só da camada de UI (convite,
  nome da cena, ícone de gesto, overlay de debug). O build vai para
  `experience/dist`, servido pelo FastAPI em `/`. A UI antiga vai para
  `/studio` (os assets dela continuam em `/static`).
- **Modo mock**: `npm run dev` com `?mock=1` reproduz frames sintéticos do
  contrato. Assim dá para desenvolver e testar sem câmera.
- **Lançador** (`scripts/experience.py`): um comando só. Escolhe a câmera
  automaticamente (descarta câmera que entrega quadro preto, como a do
  iPhone/Continuity, pelo brilho médio, só em memória), compila a experiência
  se o `dist` estiver velho, sobe o servidor e abre o navegador em tela cheia
  (kiosk, quando o navegador suportar).

## Gestos novos (servidor, por regra, eventos de borda)

São calculados sobre as features e o motion que já existem, mais os pulsos e
ombros de `body`. Os limiares ficam em `GestureConfig`, e todos os tempos usam
o relógio do frame.

| gesto | regra (resumo) |
|---|---|
| `both_arms_up` | os dois punhos acima da linha dos ombros (y menor) por `hold_seconds` |
| `swipe_left` / `swipe_right` | velocidade horizontal do punho acima do limiar, com deslocamento ≥ 0,25 da largura dos ombros em ≤ 0,5 s. A direção vale **na tela espelhada** (o swipe para a esquerda é o que a pessoa vê como esquerda), o lado do punho vai em `side`, e há cooldown de 0,8 s |
| `clap` | a distância entre os punhos cai de > 1,0 para < 0,35 largura de ombro em ≤ 0,4 s; cooldown de 0,6 s |
| `wave` | o `_WaveDetector` que já existe, agora emitido por padrão no schema 1 também |

Junta oculta continua `None`. Gesto que depende de junta ausente não dispara.

## Workers

| # | Branch | Escopo |
|---|---|---|
| X1 backend | `sprint-22-body` | `backend/vision/landmarks.py` (constantes do corpo), `backend/gestures/*`, `backend/web/payload.py`, `backend/web/pipeline.py`, `backend/web/app.py` (rotas `/` e `/studio`), `tests/test_body_payload.py`, `tests/test_gestures_v2.py`, `tests/test_web.py` |
| X2 experience | `sprint-22-experience` | `experience/**` (novo), `.gitignore` (só `experience/node_modules`, `experience/dist`) |
| X3 launcher | `sprint-22-launcher` | `scripts/experience.py`, `backend/camera/select.py` (novo), `tests/test_camera_select.py`, `tests/test_experience_launcher.py` |

Depois da integração, numa fase 2: E2E da experiência (`tests/e2e/`), job de
build no CI e o README.

## Aceite

- `uv run pytest -q` e `node --test frontend/` passam; dentro de `experience/`,
  `npm ci && npm run build && npm test` passam.
- `/` serve a experiência e `/studio` a UI antiga, e os dois funcionam com o
  servidor de teste falso.
- Os gestos novos têm testes sintéticos de positivo e de negativo.
- A experiência roda em modo mock a 60 fps num M1 com 200 ou mais partículas
  (medido no navegador, em headless, pelo worker).
- **Checkpoint humano (Victor, câmera):** `uv run python scripts/experience.py`
  abre direto em tela cheia, sem flags. O visitante consegue usar as 3 cenas
  sem instrução escrita.
