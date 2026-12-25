# Инструкция для ревью: `cortiq seedvr2-pack` (SeedVR2 fp16 → CMF, без квантования)

Дата: 2026-12-25. Автор: lands-of-lore-port (hermes-bot). Ревьюер: Мавис.
Статус: PR в апстрим НЕ отправлен — ждём ревью. Issue не открывал.

## 1. Где лежит и как получить

- Форк: https://github.com/vaskes/cmf (форк infosave2007/cmf, создан 25.12.2026)
- Ветка: `seedvr2-pack`
- Коммит: `93b7236eeedd0a2864df130417b5725a338531f3`
- Родитель: `be0d591466418a2bdf7c941b4b87af3aff1492fc` — master апстрима на 25.12.2026
  (compare GitHub: ahead_by 1, behind_by 0 — чистый fast-forward, без rewrite)

Свежий клон только ветки:

    git clone -b seedvr2-pack --single-branch https://github.com/vaskes/cmf.git cmf-review

Или в уже существующий клон апстрима:

    cd /workspace/upstream/cmf
    git fetch fork seedvr2-pack
    git diff be0d591..fork/seedvr2-pack        # полный diff ревью
    git checkout fork/seedvr2-pack              # рабочее дерево для сборки

Локальная копия патча (эквивалент diff): `/workspace/review/0001-Add-cortiq-seedvr2-pack-SeedVR2-fp16-safetensors-to-.patch` (40 KB).

## 2. Что в диффе (3 файла, +833/-0)

| Файл | Строк | Что |
|---|---|---|
| `crates/cortiq-cli/src/seedvr2pack.rs` | +773 (новый) | пакер: валидация геометрии, конфиги, стриминговая запись .cmf, 4 юнит-теста (~230 строк тестов внутри) |
| `crates/cortiq-cli/src/main.rs` | +52 | `mod seedvr2pack;`, вариант `Commands::Seedvr2Pack` (cli-args), dispatch-ветка |
| `CHANGELOG.md` | +8 | запись под `[Unreleased] / Added` (требование CONTRIBUTING) |

Порядок чтения: doc-шапка модуля (строки 1–30, контракт контейнера) → `pack()` (запись) →
`geom_of()` / `vae_geom_of()` (валидация) → тесты (нижняя треть файла).

## 3. Ключевые решения — что проверять

1. **Дефолт `raw` = байт-в-байт, без квантования.** `Codec::Raw` копирует байты источника:
   F16→F16, BF16→BF16 (два conditioning-тензора в чекпойнте BF16). Квант только если явно
   задан `--quant`/`--vae-quant`; квант-кодек применяется ТОЛЬКО к 2-D тензорам,
   `*_conditioning` и всё не-2-D (conv3d, нормы, bias) остаются raw при любом `--quant`.
   Это ответ на постановку «fp16-прод сконвертировать без квантования» — lossy-путь opt-in.
2. **Геометрия выводится из форм тензоров, не захардкожена:** vid_dim, txt_in_dim,
   inner=proj_qkv[0]/3, head_dim=norm_q[0], heads=inner/head_dim, layers (счёт
   `blocks.N.ada.txt.attn_gate` до первого пропуска), emb_dim==6·vid_dim,
   patch_in==33·4==132, patch_out==16·4==64, latent==enc_conv_out[0]/2,
   encoder.conv_in[1]==3 (RGB), decoder.conv_out[0]==3. Variant: 7b (3072/36) | 3b (2560/32) | unknown.
   Полнота поблочного набора: 26 обязательных суффикса на слой + MLP-in (proj_in или
   proj_in_gate для SwiGLU-3B). Чужой чекпойнт отклоняется (тест `geom_rejects_a_foreign_checkpoint`).
3. **ModelArch header:** `arch_name: "seedvr2"`, hidden=vid_dim, heads/kv=heads, head_dim,
   layers, vocab_size=txt_in_dim (формальность: vocab у модели нет), rms_norm_eps 1e-5,
   max_position_embeddings=0 (3D RoPE считается по разрешению, потолков нет),
   layer_types FullAttention×layers. QuantType header: F16 при raw/f16-кодеках.
4. **Конфиги внутри файла (3 U8-тензора):**
   - `dit.config_json` — рецепт NaDiT из ByteDance configs (vid/txt dims, heads, head_dim,
     expand 4, fusedrms, eps 1e-5, ada single, qk_rope, qk_norm fusedrms, patch [1,2,2],
     block_type mmdit_sr, window [4,3,3], window_method ЧЕРЕД 720pwin/720pswin по слоям,
     mlp_type normal|swiglu, vid_out_ada для 3B) + размеры conditioning;
   - `vae.config_json` — VideoAutoencoderKLWrapper, scaling 0.9152, s8/t4, latent 16,
     fp16, тайлинг 1024/128 (дефолты нода ComfyUI);
   - `seedvr2.config_json` — рецепт one-step сэмплера прода: steps 1, cfg 1.0, rescale 0,
     euler, v_lerp, lerp T=1000, timestep_transform true, seed 42, vae_seed_offset 1e6,
     resolution 640/640, color_correction lab, noise scales 0, temporal_overlap 0,
     batch_size 1, offload cpu, sdpa. Источник указан (Comfy-Org/SeedVR2 + ainvfx node v2.5.24).
5. **Стриминг и запись:** mmap источника, окно параллельного encode (`CMF_THREADS`, деф. 8),
   temp-файл → rename → `fsync` родителя (helper'ы `gguf::qwen_image_temp_path/sync_parent`,
   те же что у zimagepack/s2vpack), sha256-сайдкар `<out>.cmf.sha256`, provenance:
   tool/pipeline/variant/components/codecs/geometry/defaults/source_sha256 (sha256 обоих
   исходников, `--no-source-sha` отключает), tensor_name_policy «source names under dit./vae.».
6. **Стиль:** шаблоны — `zimagepack.rs`/`s2vpack.rs` (те же helper'ы), комментарии на английском,
   новых зависимостей нет (memmap2/sha2/serde_json уже в cortiq-cli), rustfmt НЕ прогонялся
   (в репо ручной layout — CONTRIBUTING; стилистика как у соседей).

## 4. Как воспроизвести все проверки (команды + ожидаемые числа)

Окружение: Rust stable 1.101 (workspace MSRV 1.88, edition 2024). **ВАЖНО:** `/tmp` в песочнице —
tmpfs 512 МБ; полный прогон тестов забивает его и роняет oracle-тесты. Для тестов:

    export TMPDIR=/workspace/tmptest && mkdir -p $TMPDIR

Сборка и юнит-тесты:

    cargo build -p cortiq-cli                      # ~30 с инкремент, ~7 мин чисто
    cargo test -p cortiq-cli --bin cortiq seedvr2  # ожидаем: 4 passed; 0 failed
      - pack_roundtrip_raw_is_bit_exact   (dtype+байты бит-в-байт, конфиги, sha256-сайдкар)
      - quant_codec_applies_to_2d_only    (квант только 2-D; conditioning BF16 и conv3d F16 остаются raw)
      - geom_rejects_a_foreign_checkpoint (чужой чекпойнт → ошибка «missing vid_in.proj.weight»)
      - window_methods_alternate          (чётные слои 720pwin, нечётные 720pswin)

Полный прогон (гейт перед PR):

    cargo test --workspace --no-fail-fast          # мой финальный прогон: RC=0, 244 сюиты,
                                                   # 2695 passed, 0 failed, 74 ignored
    cargo clippy -p cortiq-cli --all-targets       # по seedvr2pack.rs: 0 warnings

РЕАЛЬНЫЕ файлы (продакшн-чекапойнт Comfy-Org/SeedVR2, apache-2.0):

    mkdir -p /workspace/models/seedvr2 && cd /workspace/models/seedvr2
    curl -sL -O "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/ema_vae_fp16.safetensors"
    curl -sL -O "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_fp16.safetensors"
    # ожидаемые размеры: 501,324,814 B и 16,480,583,960 B (сверить до pack)

    cargo run -p cortiq-cli -- seedvr2-pack \
      --dit seedvr2_7b_fp16.safetensors --vae ema_vae_fp16.safetensors \
      --out seedvr2-7b.cmf
    # ожидаем (мой прогон, debug-сборка, 20 ядер):
    #   seedvr2 pack (7b): DiT vid_dim 3072 heads 24x128 layers 36 mlp gelu_tanh; VAE latent 16 ch
    #   1130 dit + 250 vae tensors, codecs: dit=raw, vae=raw
    #   1383 tensors, 16.986 GB (15.820 GiB), sha256 e16005d11bb9fbe32332e637da13faf8629f067ab0127b400a2e3cba4f3acc77, 535 s
    #   Bf16: 0.001 GB / F16: 16.981 GB

    cargo run -p cortiq-cli -- verify seedvr2-7b.cmf
    # ожидаем: ✓ envelope, sections, tensor directory (1383 tensors); ✓ all tensor hashes match; OK

Независимый ридер (stdlib+numpy, без Rust-кода — полная hash-цепочка):

    python3 python/cmf_reader.py seedvr2-7b.cmf --verify   # ожидаем: 0 problems

Бит-в-байт spot-check против источника (9 тензоров, вкл. самый большой qkv 9216×3072 и BF16
conditioning) — скрипт `/workspace/spotcheck.py` (вне репо, в форк не пушился):

    python3 /workspace/spotcheck.py               # ожидаем: 9× OK, «ALL BIT-EXACT», verify 0 problems

Готовый пак лежит в `/workspace/models/seedvr2/seedvr2-7b.cmf` (+ `.sha256`) — можно не пересобирать.

## 5. Чего в этом коммите НЕТ (область ответственности)

- **Engine-порт** (DiT forward + VAE + сэмплер + `cortiq seedvr2` run): паковщик делает валидный
  CMF-контейнер с arch `seedvr2`, но рантайм пока не умеет выполнять это семейство — `cortiq run/serve`
  на таком файле откажется (как и положено: «old reader refuses what it cannot run»); `verify`/`info`
  и python-ридер работают. Дизайн engine-порта описан отдельно (волны W0–W4, ~3.5–4.5k строк),
  по CONTRIBUTING большая фича сначала через issue.
- **3B на реальных файлах**: пакер геометрию выводит и 3B поддерживает (SwiGLU, vid_out_ada),
  но проверен только синтетикой; реальный `seedvr2_3b_fp16.safetensors` не паковал.
- **Parity с PyTorch на реальных весах**: в песочнице невозможен (нет GPU, ~6 ГБ свободной RAM);
  это шаг на прод-хосте (гейт качества против ComfyUI-прода на подмножестве пака).
- Скорость/качество Cortiq на SeedVR2 — не мерил.

## 6. Известные проблемы окружения (не кода)

- **Flaky апстрим-тест** `decision_cli::decide_oracle_leaves_a_signal_it_inherited_as_ignored_ignored`:
  тест спавнит `cortiq decide`, шлёт SIGHUP ребёнку во время 2-с задержки mock-оракля и ждёт exit 129;
  под нагрузкой ребёнок успевает завершиться раньше → exit 0. Хроника у меня: 2 fail из 4 полных прогонов,
  одиночно 5/5 pass (~9 с). К diffs отношения не имеет (путь `decide` не тронут); в PR отмечу как наблюдение.
- **/tmp 512 МБ tmpfs**: без `TMPDIR` на большой диск полный прогон забивает /tmp и роняет
  oracle-тесты (первый мой прогон: RC=101 по этой причине + flaky). С `TMPDIR=/workspace/tmptest` — RC=0.
- `/root/.hermes/attachments` в песочнице смонтирован read-only — файл в чат приложить не мог,
  поэтому патч и инструкция по путям.

## 7. Вопросы ревьюеру (решения до PR)

1. `arch_name: "seedvr2"` и заполнение ModelArch (vocab_size=txt_in_dim — заглушка,
   max_position_embeddings=0) — приемлемо для формата?
2. Дефолт `raw` (бит-в-байт) — ок? Альтернатива: дефолт `f16` (для F16-источника то же самое,
   но BF16-conditioning конвертировался бы в F16 — lossy; поэтому raw).
3. Рецепт прода (resolution 640, seed 42, lab) лежит в `seedvr2.config_json` внутри файла —
   ок как defaults-проvenance, или рецепт должен жить только в engine-коде?
4. Дробление PR: (а).packer отдельно сейчас + (б).issue с дизайном engine-порта → engine PR потом?
   CONTRIBUTING: большие фичи сначала через issue; «new converters» — штатная категория PR.
5. нужно ли перед PR прогнать паковщик на реальных 3B-файлах (скачивание ~7 ГБ)?

## 8. Следующие шаги после одобрения

1. Правки по ревью → amend/новые коммиты в ветку `seedvr2-pack` → push в форк.
2. Issue в infosave2007/cmf: дизайн SeedVR2-семейства (engine-порт, спека W0–W4) + ссылка на паковщик.
3. PR паковщика в апстрим (по шаблону PULL_REQUEST_TEMPLATE.md: build/test/clippy/CHANGELOG — всё уже зелёное).
4. Волны engine-порта отдельными PR (VAE → DiT → сэмплер+CLI → parity на проде).

## Контактные артефакты (пути в песочнице)

- Репозиторий: `/workspace/upstream/cmf` (ветка `seedvr2-pack`, remote `fork` → vaskes/cmf)
- Патч: `/workspace/review/0001-Add-cortiq-seedvr2-pack-SeedVR2-fp16-safetensors-to-.patch`
- Готовый пак: `/workspace/models/seedvr2/seedvr2-7b.cmf` (+ sha256, исходники там же)
- Spot-check скрипт: `/workspace/spotcheck.py`
- Логи прогонов: `/workspace/cmf_tests_rerun.log` (финальный, RC=0), `/workspace/cmf_tests_final.log`
  (прогон с flaky-fail), `/workspace/cmf_tests_nofail.log` (до amend, RC=0), `/workspace/seedvr2_pack.log`
- Референсы архитектуры (клоны, в форк не входят): `/workspace/upstream/SeedVR` (ByteDance),
  `/workspace/upstream/ComfyUI-SeedVR2_VideoUpscaler` (numz/ainvfx node v2.5.24)