# GB10-A の batch_exec を LiteLLM ゲートウェイ経由で動かす手順

[gb10-dual-llm-setup.md](../proxy/gb10-dual-llm-setup.md) のとおり GB10 ×2 を LiteLLM で束ねた後に、
同じ GB10-A で動いている batch_exec（Web 画面・runner）を、LiteLLM 経由で Qwen3-Coder-Next を呼ぶようにする手順。

> **この文書の位置づけ（2026-12-16）**
> 移行先で LiteLLM を入れた後、クライアントPCの Web 画面から実行すると
> 「推論サーバーに接続できません: http://127.0.0.1:11434」で止まった。その対処として作成した。
> batch_exec に `.env` の `LLM_API_KEY` を追加した版（ブランチ `fix/litellm-api-key`）が前提である。
>
> **未検証である。** 実機での確認はまだ行っていない。各手順に「何が出れば成功か」を書いたので、そこで確かめながら進めること。

## 1. なぜ設定が要るか

```
[クライアントPC のブラウザ]
          │  http://192.168.10.11:4000（Web 画面）
          ▼
[GB10-A] batch_exec ── claude（Claude Code）
          │  http://127.0.0.1:11434   ← .env の LLM_BASE_URL（変えない）
          ▼
         LiteLLM :11434（master_key で認証）
          │  model: claude-opus-4-6
          ▼
         vLLM 127.0.0.1:8000（qwen3-coder-next）
```

| | 1台構成（以前） | 2台構成（LiteLLM 導入後） |
|---|---|---|
| GB10-A の 11434 番 | vLLM コンテナ `vllm`（認証なし） | **LiteLLM**（`master_key` が必要） |
| batch_exec に要るもの | なし | **LiteLLM が動いていること** と **`.env` の `LLM_API_KEY`** |

- batch_exec の接続先 `127.0.0.1:11434` の先が、vLLM から LiteLLM に入れ替わった。
  LiteLLM が止まっていると、11434 番で誰も待ち受けておらず「**接続できません**」になる。
- LiteLLM は `master_key` のないリクエストを断る。`.env` に `LLM_API_KEY` を書かないと「**HTTP 401**」になる。
- `LLM_BASE_URL`（`http://127.0.0.1:11434`）と `LLM_MODEL`（`claude-opus-4-6`）は**変えない**。
  LiteLLM の `model_name: claude-opus-4-6` が GB10-A の Qwen3-Coder-Next に振り分ける。

## 2. 手順

作業はすべて GB10-A の端末で行う。batch_exec の設置フォルダは `/opt/Batch_Exec` とする。

### 手順1：batch_exec を `LLM_API_KEY` 対応版に更新する

```bash
cd /opt/Batch_Exec
git pull
grep -n "LLM_API_KEY" godoc_agent/config.py   # 行が出れば対応版
.venv/bin/python -m pytest                    # 最後に「N passed」と出ればよい
```

コードを更新したので、Web 画面は `restart` する（`reload` では新しいコードが読み込まれない）。
実行中のバッチがあれば止まるので、終わってから行う。

```bash
sudo systemctl restart godoc-web.service
systemctl status godoc-web.service   # active (running) ならよい
```

### 手順2：LiteLLM が 11434 番で待ち受けていることを確かめる

```bash
ss -ltnp | grep 11434          # LISTEN の行が出ること
systemctl status litellm       # active (running) であること
```

- **何も出ない／`could not be found`**：LiteLLM が動いていない。端末で手動起動したまま閉じた、
  GB10 を再起動した、などが考えられる。[gb10-dual-llm-setup.md の 7.3](../proxy/gb10-dual-llm-setup.md#73-起動) の
  systemd サービスを作り、`sudo systemctl enable --now litellm` で起動する（再起動後も自動で立ち上がる）。
- **`failed` / 再起動を繰り返す**：`journalctl -u litellm -n 50` で原因を見る。
  よくあるのは、1台構成の `vllm` コンテナが 11434 番を握っている場合（`docker ps` で確かめ、
  `docker update --restart no vllm && docker stop vllm`）。

LiteLLM の先にある vLLM（Qwen）も動いていることを確かめる。

```bash
docker ps --filter name=vllm-qwen        # STATUS が Up であること
curl -s http://127.0.0.1:8000/v1/models  # qwen3-coder-next が出ること
```

### 手順3：`master_key` で LiteLLM に問い合わせられることを確かめる

`<master_key>` は LiteLLM の設定ファイル（`/home/<ユーザー名>/litellm/litellm-config.yaml`）の
`general_settings.master_key` の値。

```bash
# 鍵なし → 401 が返ること（認証が効いている）
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:11434/v1/models

# 鍵あり → claude-opus-4-6 と claude-opus-4-7 が出ること
curl -s http://127.0.0.1:11434/v1/models -H "Authorization: Bearer <master_key>"
```

batch_exec の事前チェックも、これと同じ問い合わせを行う。

### 手順4：`.env` に `LLM_API_KEY` を書く

```bash
cd /opt/Batch_Exec
nano .env
```

次の行を足す（`LLM_BASE_URL` の下がわかりやすい）。値は手順3の `<master_key>` と**完全に同じ**にする。

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434
LLM_API_KEY=<master_key>
LLM_MODEL=claude-opus-4-6
LLM_NUM_CTX=262144
```

- `LLM_BASE_URL`・`LLM_MODEL` は変えない（1章）。
- `LLM_NUM_CTX` は GB10-A の vLLM の `--max-model-len`（262144）と同じ値のままにする。
- `.env` に鍵が入ったので、Web 画面の実行ユーザー（`godoc-web.service` の `User=`）だけが読めるようにする。

```bash
ls -l .env        # 所有者が Web 画面の実行ユーザーであること
chmod 600 .env
```

### 手順5：Web 画面に `.env` を読み直させる

```bash
sudo systemctl reload godoc-web.service
```

`reload` は実行中のバッチを止めず、次の実行から反映する。

### 手順6：少ない件数で試しに実行する

**端末から**（結果がその場で見える）：

```bash
cd /opt/Batch_Exec
.venv/bin/python -m godoc_agent.runner --repo /srv/repos/myapp --out ./out --limit 1 --run-id trial-litellm
```

- 事前チェックで止まらず、1件が `done` になればよい。
- 同時に別の端末で `docker logs -f vllm-qwen` を見ると、リクエストが来ていることがわかる。

**クライアントPCの Web 画面から**：対象を絞って実行し、状態が「成功」になることを確かめる。

## 3. 確認チェックリスト

- [ ] `grep LLM_API_KEY godoc_agent/config.py` で行が出る（対応版のコード）
- [ ] `ss -ltnp | grep 11434` に LiteLLM が出て、`systemctl is-enabled litellm` が `enabled`
- [ ] 鍵なしの `curl .../v1/models` が 401、鍵ありで `claude-opus-4-6` が出る
- [ ] `.env` の `LLM_API_KEY` が `master_key` と同じで、`.env` の権限が `-rw-------`
- [ ] runner の `--limit 1` が `done` になり、`docker logs vllm-qwen` にリクエストが来る
- [ ] クライアントPCの Web 画面からの実行が「成功」になる
- [ ] GB10-A を再起動した後も、LiteLLM が自動で立ち上がり、Web 画面から実行できる

## 4. トラブルシューティング

| 症状（batch_exec のエラー） | 原因と対処 |
|---|---|
| `推論サーバーに接続できません: http://127.0.0.1:11434` | 11434 番で LiteLLM が待ち受けていない。手順2 |
| `推論サーバーがエラーを返しました: ... (HTTP 401)。... LLM_API_KEY ...` | `.env` に `LLM_API_KEY` がない、または `master_key` と違う。手順3・4 の後、手順5 の `reload` を忘れていないか |
| 対応版に更新したのに 401 が続く | 手順1の `restart` をしていない（古いコードのまま動いている）。`sudo systemctl restart godoc-web.service` |
| `モデル 'claude-opus-4-6' が推論サーバーにありません（提供中: ...）` | `.env` の `LLM_MODEL` が LiteLLM の `model_name` と一致していない。`claude-opus-4-6` にする |
| 事前チェックは通るが、各ファイルが失敗する | LiteLLM の先の vLLM（`vllm-qwen`）が止まっている、または応答が遅い。`docker logs vllm-qwen`・`journalctl -u litellm -n 50` を見る。LiteLLM の `timeout: 600`（秒）を超える応答も失敗になる |
| 端末からは成功するが、Web 画面からは 401 | Web 画面が `.env` を読み直していない。`sudo systemctl reload godoc-web.service` |

## 関連文書

- [gb10-dual-llm-setup.md](../proxy/gb10-dual-llm-setup.md)：GB10 ×2 と LiteLLM の構築手順（本書の前提）
- [litellm-config.yaml](../proxy/litellm-config.yaml)：LiteLLM の設定（`model_name`・`master_key`）
- [web_ui.md](../web_ui.md)：Web 画面の設置・`reload`／`restart` の使い分け
- [workflow.md](../workflow.md)：runner の事前チェックの内容
