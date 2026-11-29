# uv-torch-setup

現在のマシンに合う PyTorch の配布元を調べ、実行場所の uv プロジェクトに設定する Python パッケージです。Python 3.11 以降と、PATH から実行できる uv が必要です。uv 0.12.10 で検証しています。

## インストール

リポジトリを clone したディレクトリで次を実行します。

```powershell
uv tool install .
```

## CLI

対象プロジェクトのルートまたはサブディレクトリで実行します。

```powershell
uv-torch-setup detect
uv-torch-setup install
uv-torch-setup install --torch-backend cpu --torch-version 2.15.0
uv-torch-setup install --with-torchvision --with-torchaudio
```

`detect` はプロジェクトの設定を変更せず、結果を標準出力に2行で表示します。

```text
backend=cu132
index url=https://download.pytorch.org/whl/cu132
```

| オプション | 動作 |
|---|---|
| `--torch-backend` | 既定は `auto`。明示する場合は、その uv が対応する `cpu`、`cu132`、`xpu` などを指定します。 |
| `--torch-version` | 指定すると torch のバージョンを固定します。省略すると、選択された配布元で uv add が通常どおりバージョンを解決します。 |
| `--with-torchvision` | torchvision を一緒に解決し、install では依存にも追加します。 |
| `--with-torchaudio` | torchaudio を一緒に解決し、install では依存にも追加します。 |

両コマンドとも uv 管理対象外では何も表示せず終了します。管理対象でもワークスペースルートに `uv.lock` がない場合は、標準エラーに警告を出して終了します。この2つの終了コードは 0 です。解決・インストールに失敗した場合は非ゼロになります。

`install` は検出した URL を名前付きインデックスとして uv add に渡します。依存を追加するプロジェクト、バージョン制約、ロックと同期は、現在のディレクトリから実行した uv add に従います。ワークスペースのメンバーではそのメンバーの依存と共有ロックが更新されます。コマンドの再実行で配布元を切り替えられます。Git で共有する際は pyproject.toml と uv.lock を一緒に扱ってください。

## Python API

```python
from uv_torch_setup import detect, install

result = detect()
if result is not None:
    print(result.backend)
    print(result.index_url)

# 実際にプロジェクトへ反映する場合
# install(torch_backend="auto", torch_version="2.15.0", with_torchvision=True)
```

両関数は現在の作業ディレクトリを基準に動作し、成功すると `DetectionResult` を返します。対象外では `None`、ロックがない場合は `MissingLockWarning` と `None`、uv の実行失敗時には `SetupError` です。
