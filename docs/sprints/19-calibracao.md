# Sprint 19 — Calibração guiada por sinais locais

Roadmap: proposta S19 em `docs/ROADMAP-v3.md` (branch `docs/roadmap-v3-2026-11-24`).
Integração: branch `sprint-19`, criada a partir de `main` (`b18889d`). `sprint-16`
não está em `main` nem tem PR aberto, então S19 não depende dela.

## Objetivo

Orientar a pessoa a se enquadrar e a tentar um gesto simples usando **apenas**
sinais que o pipeline já produz (pose detectada, juntas dos braços com
visibilidade, `shoulder_width`, fps, eventos de gesto). Não grava vídeo, frames,
rosto nem malha. Não declara postura, saúde ou confiança inventada. Ausência de
corpo **nunca** vira `idle`.

## Contrato (fonte única entre backend e frontend)

Arquivo de exemplos: `docs/sprints/19-calibration.contract.json`. Os testes dos
dois lados leem esse arquivo, e ninguém altera o arquivo sem passar pelo maestro.

### `frame` ganha `guidance` (sempre presente)

```json
"guidance": {
  "version": 1,
  "state": "no_body | partial | too_far | too_close | ready",
  "missing_joints": ["LEFT_WRIST"],
  "edges": ["top", "bottom", "left", "right"],
  "shoulder_width": 0.24,
  "ready_seconds": 0.4,
  "stable": false,
  "stream": "ok | degraded"
}
```

Regras (calculadas **no servidor**, em `backend/web/guidance.py`):

1. **Juntas exigidas** = `ARM_LANDMARKS` (6 juntas: ombro, cotovelo e punho de
   cada lado). Nomes = `PoseLandmark.name`, na ordem de `ARM_LANDMARKS`.
2. **Precedência do `state`** (o primeiro que valer ganha):
   - `no_body`: `snapshot.detected` é falso. `missing_joints=[]`, `edges=[]`,
     `shoulder_width=null`.
   - `partial` (falta junta): alguma junta exigida está ausente ou tem
     `visibility < visibility_threshold` (o mesmo de `WebConfig`), ou
     `shoulder_width` é `null`. `missing_joints` lista as ausentes ou pouco
     visíveis.
   - `too_far`: `shoulder_width < shoulder_width_min`.
   - `too_close`: `shoulder_width > shoulder_width_max`. Pode vir com `edges`:
     estar perto demais é o que corta o quadro, então essa regra vem antes da
     regra de borda.
   - `partial` (borda): alguma junta presente está fora de `[margin, 1 - margin]`
     em x ou y. Nesse caso `missing_joints=[]`.
   - `ready`: nenhuma das anteriores.

   *Revisado durante a sprint:* na versão inicial, junta na borda vinha antes de
   `too_close`, o que contradizia o exemplo `too_close` do contrato. A
   inconsistência foi apontada pelo Codex.
3. **`edges`**: bordas **cruas, sem espelhamento** em que alguma junta presente
   (com qualquer visibilidade) passa de `margin`: `x < margin` → `left`,
   `x > 1 - margin` → `right`, `y < margin` → `top`, `y > 1 - margin` → `bottom`.
   Ordem fixa: `top`, `bottom`, `left`, `right`, sem duplicatas. Esse campo é
   preenchido em **qualquer** state com pose detectada, inclusive `too_close`.
4. **`shoulder_width`**: `features.shoulder_width` arredondado com 3 casas, ou
   `null`. Se for `null` com pose detectada, o state é `partial` (falta junta).
5. **`ready_seconds`**: tempo **contínuo** em `ready`, medido pelo
   `snapshot.timestamp` e nunca contando frames (regra do S04). Zera ao sair de
   `ready` e também quando o intervalo entre frames passa de `max_gap`. Tem 2
   casas. `stable = ready_seconds >= stable_seconds`.
6. **`stream`**: `degraded` quando `fps < min_fps`; caso contrário, `ok`. Não
   muda o `state`.
7. Parâmetros num `GuidanceConfig` congelado, com defaults: `margin=0.03`,
   `shoulder_width_min=0.12`, `shoulder_width_max=0.45`, `stable_seconds=1.0`,
   `max_gap=0.30`, `min_fps=10.0`. Os limites de distância são **heurísticas**
   ainda não calibradas com câmera. O docstring precisa dizer isso.

### `hello` ganha `guidance`

```json
"guidance": { "version": 1, "stable_seconds": 1.0, "min_fps": 10.0 }
```

Só serve para o frontend exibir "mantenha a posição por 1 s". O browser não recalcula nada.

## Escopo por agente

### Backend — Codex (worktree filho, branch `sprint-19-backend`)

Pode tocar: novo `backend/web/guidance.py`, `backend/web/payload.py`,
`backend/web/pipeline.py`, `backend/web/app.py` (só se for preciso passar config),
novo `tests/test_guidance.py`, `tests/test_web.py`.

Não tocar: `frontend/`, `README.md`, `docs/`, `backend/web/recorder.py`, o
contrato JSON.

- `GuidanceTracker.update(snapshot, features, fps) -> dict`: lógica pura, sem
  câmera e sem MediaPipe, com estado mínimo (início do `ready` e último timestamp).
- Um tracker por sessão do pipeline, criado no mesmo lugar que os trails/motion.
- Testes:
  - cada exemplo do contrato JSON é reproduzido por snapshots sintéticos e o
    dict sai **igual**, campo a campo;
  - precedência (`partial` vence `too_close`);
  - `edges` cru (punho esquerdo com x=0.99 → `right`);
  - `ready_seconds` por tempo, zerando com gap > `max_gap`;
  - junta com visibilidade 0.49 → `missing`;
  - `no_body` nunca produz `idle`;
  - `frame_message` sempre tem `guidance` e `hello` tem `guidance`.
- Gate: `uv run pytest -q` verde.

### Frontend — Cursor (worktree filho, branch `sprint-19-frontend`)

Pode tocar: novo `frontend/calibration.js` (+ `calibration.test.js`),
`frontend/app.js`, `frontend/index.html`, `frontend/style.css`.

Não tocar: `backend/`, `tests/`, `README.md`, `docs/`, os outros módulos de
`frontend/*.js`.

- `calibration.js` puro (sem DOM), ES module igual aos vizinhos:
  - `messageFor(guidance)` → texto pt-BR por state. Em `partial`, cita o
    braço/junta faltando e a borda **já espelhada para exibição** (`left` cru →
    "direita" na tela). Em `no_body`, diz "Nenhuma pessoa detectada" e nunca
    "parado"/"idle". Nenhum texto fala em confiança, porcentagem, postura ou saúde.
  - Máquina de etapas: `framing` → `gesture` → `done`.
    - `framing` → `gesture` quando `guidance.stable === true`.
    - `gesture` → `done` quando `frame.gestures` contém `arm_raised` (evento do
      servidor).
    - Volta a `framing` se `state !== "ready"` por mais de 1.0 s, medido pelo
      `frame.timestamp`.
    - `reset()` reinicia.
    - `stream === "degraded"` mostra aviso, mas não muda a etapa.
- UI: painel "Calibração" com botão para abrir e fechar, mensagem atual, barra
  de "mantenha a posição" (`ready_seconds / hello.guidance.stable_seconds`, limitada
  a 1) e etapa atual. Acessível: `aria-live="polite"` na mensagem e botões com
  label.
- `app.js` só repassa `frame.guidance`/`frame.gestures`/`frame.timestamp` ao
  módulo. Não calcula feature nem distância.
- Testes `node --test`: todos os exemplos do contrato JSON (lido com
  `fs.readFileSync` a partir de `../docs/sprints/19-calibration.contract.json`)
  produzem mensagem não vazia; espelhamento das bordas; transições da máquina,
  incluindo volta por timeout e degraded sem troca de etapa; nenhuma mensagem
  contém "idle", "parado", "%" ou "confiança".
- Gate: `node --test frontend/` verde.

## Aceite (gates)

- `uv run pytest -q` e `node --test frontend/` verdes na `sprint-19` integrada.
- Diff de cada agente dentro do escopo.
- README: linha S19 na tabela de Status + "Decisões do Sprint 19" (maestro).
- **Checkpoint humano (Victor, câmera):** testar se as instruções resolvem
  enquadramento + `arm_raised` sem ajuda. Registrar conclusão, tempo, falhas e
  estados sem orientação útil. Não persistir imagens. Os limites de
  `shoulder_width` serão ajustados depois desse teste.
