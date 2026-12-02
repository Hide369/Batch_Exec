# Windows の VS Code（Claude Code + ローカルLLM）で C#・C++ をビルド・テストする

Windows の VS Code に Claude Code 拡張を入れ、モデルは GB10 のローカルLLM（[vllm-gb10-coding-agent.md](vllm-gb10-coding-agent.md) の構成）を使っている状態で、
**C# と C++ のビルドとテストができない**ときに、環境を整える手順。

```
Windows（VS Code）
  ├─ Claude Code 拡張 ──LAN──> GB10（LiteLLM → vLLM）   ← 考えるのはローカルLLM
  └─ ターミナル（PowerShell / Git Bash）
        ├─ dotnet build / dotnet test                   ← 実際にビルドするのは Windows 側の道具
        └─ cmake / cl.exe / ctest
```

- **Claude Code はビルドの道具を持っていない。** ビルドやテストは、Claude Code が Windows のターミナルで `dotnet` や `cmake` を実行して行う。Windows 側に SDK・コンパイラが無ければ、モデルが何であっても失敗する
- モデルをローカルLLMにしていることは、ビルドできるかどうかには関係しない。ただし Claude（Anthropic のモデル）よりコマンドの選び方やエラーの読み方がぶれやすいので、[4.](#4-claude-code-に正しいコマンドを教える) でコマンドを固定しておく

コマンドは、特に断りがなければ Windows の PowerShell で実行する。

## 目次

- [0. 原因を切り分ける](#0-原因を切り分ける)
- [1. C#：.NET SDK と拡張を入れる](#1-cnet-sdk-と拡張を入れる)
- [2. C++：Build Tools・CMake と拡張を入れる](#2-cbuild-toolscmake-と拡張を入れる)
- [3. C++：MSVC を読み込んだ状態で VS Code を起動する](#3-cmsvc-を読み込んだ状態で-vs-code-を起動する)
- [4. Claude Code に正しいコマンドを教える](#4-claude-code-に正しいコマンドを教える)
- [5. 動作を確かめる](#5-動作を確かめる)
- [つまずきやすいところ](#つまずきやすいところ)

## 0. 原因を切り分ける

まず、**Claude Code を通さずに**自分のターミナルで確かめる。ここで失敗するなら環境の問題、ここで通って Claude Code からだけ失敗するならモデル・指示の問題。

```powershell
dotnet --version        # C#：バージョンが出れば .NET SDK はある
cmake --version         # C++：CMake
cl                      # C++：MSVC（普通の PowerShell では「認識されません」が正常。3. で解決する）
```

|結果|原因|対処|
|---|---|---|
|`dotnet` が認識されない|.NET SDK が無い、または入れた後に VS Code を再起動していない|[1.](#1-cnet-sdk-と拡張を入れる)|
|`cmake` が認識されない|CMake が無い|[2.](#2-cbuild-toolscmake-と拡張を入れる)|
|Developer PowerShell でも `cl` が認識されない|Build Tools に C++ のワークロードが入っていない|[2.](#2-cbuild-toolscmake-と拡張を入れる)|
|Developer PowerShell なら `cl` が動く|VS Code を普通に起動しているため、MSVC の環境変数が無い|[3.](#3-cmsvc-を読み込んだ状態で-vs-code-を起動する)|
|自分のターミナルでは通るが、Claude Code からは失敗する|モデルが違うコマンドを打っている・別のフォルダで実行している|[4.](#4-claude-code-に正しいコマンドを教える)|

## 1. C#：.NET SDK と拡張を入れる

```powershell
winget install Microsoft.DotNet.SDK.10
```

- 既存のプロジェクトが別のバージョン（`<TargetFramework>net8.0</TargetFramework>` など）なら、そのバージョンの SDK（`Microsoft.DotNet.SDK.8`）も入れる。`dotnet --list-sdks` で入っているものを確認できる
- 入れたら **VS Code をすべて閉じて起動し直す**（PATH は起動時にしか読まれない）

VS Code の拡張機能から **C# Dev Kit** を入れる（**C#** 拡張も一緒に入る）。

テストプロジェクトが無い場合の作り方（例：`MyApp` をテストする）:

```powershell
dotnet new sln -n MyApp
dotnet new classlib -n MyApp -o src/MyApp
dotnet new xunit    -n MyApp.Tests -o tests/MyApp.Tests
dotnet sln add src/MyApp tests/MyApp.Tests
dotnet add tests/MyApp.Tests reference src/MyApp
```

ビルドとテスト（ソリューションのあるフォルダで）:

```powershell
dotnet build
dotnet test
```

テストは VS Code 左の「テスト」（フラスコのアイコン）からも実行できる。

## 2. C++：Build Tools・CMake と拡張を入れる

Visual Studio 本体は要らない。コンパイラ（MSVC）だけを入れる。

```powershell
# MSVC（「C++ によるデスクトップ開発」に当たるワークロード）
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

# CMake と Ninja
winget install Kitware.CMake
winget install Ninja-build.Ninja
```

- Build Tools をすでに入れている場合は「Visual Studio Installer」を開き、**C++ によるデスクトップ開発**にチェックが入っているか確認する。入っていなければ「変更」から追加する
- 新しい版の Build Tools でもよい。その場合、以降の「2022」は入れた版に読み替える

VS Code の拡張機能から **C/C++** と **CMake Tools** を入れる。

テストには GoogleTest を使う例を示す。`CMakeLists.txt`（最小例）:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyApp CXX)
set(CMAKE_CXX_STANDARD 17)

# MSVC でソースの日本語（UTF-8）を正しく扱う
if(MSVC)
  add_compile_options(/utf-8)
endif()

add_library(mylib src/mylib.cpp)
target_include_directories(mylib PUBLIC include)

# GoogleTest（初回の configure でインターネットから取得する）
include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)   # MSVC のランタイム不一致を防ぐ
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(mylib_test tests/mylib_test.cpp)
target_link_libraries(mylib_test PRIVATE mylib GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(mylib_test)
```

- インターネットに出られない PC では、GoogleTest の zip を社内に置いて `URL` をそのパスに変える

## 3. C++：MSVC を読み込んだ状態で VS Code を起動する

**C++ がビルドできない原因として最も多いのがここ。** MSVC（`cl.exe`）は、普通の PowerShell や Git Bash からは見えない。
Claude Code が使うターミナルは VS Code の環境変数を引き継ぐので、**VS Code 自体を MSVC の環境変数が入った状態で起動する**。

### 方法A：Developer PowerShell から起動する（手軽）

1. スタートメニューから **Developer PowerShell for VS 2022** を開く
2. プロジェクトのフォルダへ移動して VS Code を起動する

```powershell
cd C:\path\to\MyApp
code .
```

- すでに VS Code が開いていると、その（環境変数の無い）ウィンドウで開かれることがある。**VS Code をすべて閉じてから**実行する

### 方法B：毎回の手間を省く（PowerShell のプロファイルに書く）

`notepad $PROFILE` で開き、次を追記する。以降は普通の PowerShell から `code .` で起動しても MSVC が使える。

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
if ($vs) { & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation | Out-Null }
```

- PowerShell の起動が1〜2秒遅くなる
- 「スクリプトの実行が無効」と出る場合は `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` を実行する

### 方法C：CMake Tools に任せる（VS Code のボタンでビルドする場合）

CMake Tools の「キットを選択」で **Visual Studio Build Tools 2022 Release - amd64** を選ぶと、CMake Tools のビルド・テストボタンは MSVC を読み込んで動く。
ただし **Claude Code がターミナルで打つ `cmake` には効かない**ので、Claude Code にビルドさせるなら方法A か B も行う。

### ビルドとテスト（プロジェクトのフォルダで）

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

## 4. Claude Code に正しいコマンドを教える

ローカルLLMは、プロジェクトの構成からビルド方法を推測するのが Claude ほど得意ではない。
**プロジェクトの直下に `CLAUDE.md` を置き、コマンドをそのまま書いておく**と、推測しなくて済むので失敗が大きく減る。

C# の例（`CLAUDE.md`）:

```markdown
# ビルドとテスト

- OS は Windows。シェルのコマンドはこのフォルダ（MyApp.sln のある場所）で実行する
- ビルド: `dotnet build`
- テスト: `dotnet test`
- テストを1つだけ: `dotnet test --filter "FullyQualifiedName~<テスト名>"`
- コードを変えたら、必ず `dotnet test` を実行して全件通ることを確かめてから終える
```

C++ の例（`CLAUDE.md`）:

```markdown
# ビルドとテスト

- OS は Windows。コンパイラは MSVC（cl.exe）。シェルのコマンドはこのフォルダ（CMakeLists.txt のある場所）で実行する
- 初回だけ: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug`
- ビルド: `cmake --build build`
- テスト: `ctest --test-dir build --output-on-failure`
- g++ や make は使わない（入っていない）
- コードを変えたら、必ずビルドとテストを実行して全件通ることを確かめてから終える
```

頼み方も具体的にする。

|ぶれやすい頼み方|確実な頼み方|
|---|---|
|「ビルドして」|「`dotnet build` を実行して、エラーがあれば直して」|
|「テストが通るようにして」|「`ctest --test-dir build --output-on-failure` を実行し、失敗したテストの原因を直して、もう一度実行して」|

## 5. 動作を確かめる

1. 3. の方法で VS Code を開き直す
2. VS Code のターミナルで `dotnet --version` と `cl` が動くことを確かめる（`cl` はバージョンと使い方が表示されれば成功）
3. 自分のターミナルで、1. または 3. のビルド・テストコマンドが通ることを確かめる
4. Claude Code に「`dotnet test`（C++ なら `ctest --test-dir build --output-on-failure`）を実行して結果を見せて」と頼み、同じ結果になることを確かめる

## つまずきやすいところ

|症状|原因|対処|
|---|---|---|
|`'cl' は、内部コマンド…として認識されていません`|MSVC の環境変数が無い|[3.](#3-cmsvc-を読み込んだ状態で-vs-code-を起動する)。VS Code をすべて閉じてから起動し直す|
|CMake が `No CMAKE_CXX_COMPILER could be found`|同上|同上。一度失敗した `build` フォルダは消してから configure し直す|
|`dotnet` が認識されない（入れたはずなのに）|PATH の変更が VS Code に反映されていない|VS Code をすべて閉じて起動し直す。だめなら Windows を再起動|
|`dotnet test` が「テストが見つかりません」|テストプロジェクトがソリューションに入っていない|`dotnet sln add tests/<テストプロジェクト>`|
|`LNK1104: ファイル '…exe' を開くことができません`|前回のテスト実行ファイルがまだ動いている・ロックされている|実行中のプロセスを止める。ウイルス対策ソフトのスキャン中なら少し待つ|
|`error MSB3027` / ファイルがロックされている|VS Code の C# 拡張やデバッガーが掴んでいる|デバッグを止めてから再実行|
|日本語のコメントで `C4819` の警告や文字化け|MSVC がソースを Shift_JIS として読んでいる|`CMakeLists.txt` に `/utf-8` を付ける（[2.](#2-cbuild-toolscmake-と拡張を入れる) の例）|
|パスに日本語・空白があるとビルドが不安定|一部の道具が非 ASCII のパスに弱い|プロジェクトを `C:\dev\MyApp` のような英数字だけのパスに置く|
|Claude Code が `g++` や `make` を実行しようとする|モデルが Linux の手順を推測している|[4.](#4-claude-code-に正しいコマンドを教える) の `CLAUDE.md` に「使わない」と書く|
|Claude Code がビルドを打たずに「完了しました」と言う|モデルの道具呼び出しが不安定|コマンドを名指しして頼む。直らなければ [vllm-gb10-coding-agent.md の「つまずきやすいところ」](vllm-gb10-coding-agent.md#つまずきやすいところ)（道具を呼ばない）を確認する|
|自分のターミナルでは通るが、Claude Code からだけ失敗する|Claude Code が別のフォルダで実行している、または MSVC の無いシェルを使っている|Claude Code に `pwd` と `where cl`（Git Bash なら `which cl`）を実行させて確かめる|

## 関連

- [vllm-gb10-coding-agent.md](vllm-gb10-coding-agent.md) — GB10 の vLLM + gpt-oss-120b で Codex と Claude Code を使う（Claude Code の接続設定）
- [../proxy/gb10-dual-llm-setup.md](../proxy/gb10-dual-llm-setup.md) — GB10 を2台並べてモデルを切り替える
