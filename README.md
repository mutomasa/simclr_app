# SimCLR Visualization Application

🖼️ **Simple Framework for Contrastive Learning of Visual Representations** のStreamlit可視化アプリケーション

## 📋 概要

このアプリケーションは、SimCLR（Simple Framework for Contrastive Learning of Visual Representations）モデルの可視化と分析を行うためのインタラクティブなWebアプリケーションです。

### 🎯 主な機能

- **🤖 モデル管理**: 複数のエンコーダーバックボーン（ResNet18/50、EfficientNet、MobileNet）をサポート
- **🖼️ 画像分析**: 画像の前処理、データ拡張、特徴抽出の可視化
- **🔍 埋め込み可視化**: t-SNEを使用した埋め込み空間の可視化
- **📊 類似度分析**: コサイン類似度行列の計算と可視化
- **📈 トレーニング履歴**: トレーニング曲線と統計情報の表示
- **⚙️ デバッグ情報**: モデル情報、システム情報、メモリ使用量の詳細表示

## 🏗️ アーキテクチャ

```
simcrl_app/
├── app.py                 # メインStreamlitアプリケーション
├── src/
│   └── simcrl_model.py    # SimCLRモデルマネージャー
├── tests/                 # テストファイル
├── data/                  # データディレクトリ
├── models/                # 保存されたモデル
├── pyproject.toml         # プロジェクト設定
└── README.md             # このファイル
```

## 🚀 インストール

### 前提条件

- Python 3.8以上
- PyTorch 2.0以上
- CUDA対応GPU（推奨）

### インストール手順

1. **リポジトリのクローン**
```bash
git clone <repository-url>
cd simcrl_app
```

2. **依存関係のインストール**

**uvを使用（推奨）:**
```bash
uv sync
```

**pipを使用:**
```bash
pip install -r requirements.txt
```

3. **アプリケーションの起動**
```bash
uv run streamlit run app.py --server.port 8503
```

または

```bash
streamlit run app.py --server.port 8503
```

## 📖 使用方法

### 1. モデルの作成

1. サイドバーの「🤖 モデル設定」セクションで以下を設定：
   - **エンコーダー**: ResNet18/50、EfficientNet、MobileNetから選択
   - **投影次元**: 32-512の範囲で設定
   - **温度パラメータ**: 0.1-2.0の範囲で設定

2. 「モデルを作成」ボタンをクリック

### 2. 画像のアップロード

1. サイドバーの「🖼️ 画像アップロード」セクションで画像ファイルをアップロード
2. または「サンプル画像を生成」ボタンでサンプル画像を作成

### 3. 分析の実行

#### 🖼️ 画像分析タブ
- **画像前処理**: 元画像とデータ拡張後の画像を比較
- **特徴抽出**: 埋め込みと投影の計算

#### 🔍 埋め込み可視化タブ
- **t-SNE可視化**: 埋め込み空間の2次元可視化
- **埋め込み統計**: 統計情報と分布の表示

#### 📊 類似度分析タブ
- **類似度行列**: コサイン類似度の計算と可視化
- **類似度統計**: 統計情報と分布の表示

#### 📈 トレーニング履歴タブ
- **トレーニングシミュレーション**: シミュレーションデータの生成
- **トレーニング曲線**: 損失、精度、学習率の可視化

#### ⚙️ デバッグ情報タブ
- **モデル情報**: 詳細なモデル設定とパラメータ数
- **システム情報**: PyTorch、CUDA、GPU情報
- **メモリ使用量**: GPUメモリの詳細
- **生データ**: 埋め込みと類似度行列の生データ

## 🔧 技術仕様

### サポートされているエンコーダー

- **ResNet18**: 軽量で高速、一般的な用途に適している
- **ResNet50**: より深いネットワーク、高精度が期待できる
- **EfficientNet-B0**: 効率的なアーキテクチャ、バランスの取れた性能
- **MobileNetV3-Small**: モバイル向け、軽量で高速

### データ拡張

SimCLRの論文に基づくデータ拡張パイプライン：

1. **RandomResizedCrop**: ランダムなサイズ変更とクロップ
2. **RandomHorizontalFlip**: ランダムな水平反転
3. **ColorJitter**: 色調整（明度、コントラスト、彩度、色相）
4. **RandomGrayscale**: ランダムなグレースケール変換
5. **Normalization**: ImageNet統計による正規化

### コントラスティブ損失

NT-Xent（Normalized Temperature-scaled Cross Entropy）損失：

```
L = -log(exp(sim(z_i, z_j) / τ) / Σ_k exp(sim(z_i, z_k) / τ))
```

- `z_i, z_j`: 同じ画像の異なる拡張バージョンの投影
- `τ`: 温度パラメータ
- `sim`: コサイン類似度

## 📊 可視化機能

### 1. 埋め込み可視化
- **t-SNE**: 高次元埋め込みの2次元可視化
- **散布図**: クラス別の色分け表示
- **統計情報**: 平均、標準偏差、最小値、最大値

### 2. 類似度分析
- **ヒートマップ**: コサイン類似度行列の可視化
- **ヒストグラム**: 類似度分布の表示
- **統計情報**: 平均、最大、最小、標準偏差

### 3. トレーニング履歴
- **損失曲線**: エポックごとの損失変化
- **精度曲線**: エポックごとの精度変化
- **学習率曲線**: 学習率スケジューラーの動作
- **複合グラフ**: 損失と精度の同時表示

## 🐛 トラブルシューティング

### よくある問題

1. **モデル作成エラー**
   - PyTorchとtorchvisionが正しくインストールされているか確認
   - CUDAが利用可能な場合、GPUドライバーが最新か確認

2. **t-SNE可視化エラー**
   - scikit-learnがインストールされているか確認
   - データが十分にあるか確認（最低3サンプル必要）

3. **メモリ不足エラー**
   - バッチサイズを小さくする
   - 画像サイズを小さくする
   - GPUメモリを確認

4. **依存関係エラー**
   - `uv sync` または `pip install -r requirements.txt` を実行
   - Pythonバージョンが3.8以上か確認

### デバッグ情報

デバッグ情報タブで以下を確認できます：
- モデルの詳細設定
- システム情報
- GPUメモリ使用量
- 生データの形状と内容

## 🔄 更新履歴

### v0.1.0 (2024-08-03)
- 初期リリース
- SimCLRモデルの実装
- 基本的な可視化機能
- Streamlitアプリケーション
- デバッグ情報タブ

## 🤝 貢献

1. このリポジトリをフォーク
2. 機能ブランチを作成 (`git checkout -b feature/amazing-feature`)
3. 変更をコミット (`git commit -m 'Add amazing feature'`)
4. ブランチにプッシュ (`git push origin feature/amazing-feature`)
5. プルリクエストを作成

## 📄 ライセンス

このプロジェクトはMITライセンスの下で公開されています。詳細は[LICENSE](LICENSE)ファイルを参照してください。


## 🙏 謝辞

- [SimCLR論文](https://arxiv.org/abs/2002.05709)の著者
- [PyTorch](https://pytorch.org/)開発チーム
- [Streamlit](https://streamlit.io/)開発チーム
- [Plotly](https://plotly.com/)開発チーム

