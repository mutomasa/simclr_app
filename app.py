"""
SimCLR Streamlit Visualization Application
Interactive web application for SimCLR model visualization and analysis.
"""

import streamlit as st
import time
import os
import tempfile
import pandas as pd
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
import sys
sys.path.append('src')
from simcrl_model import SimCLRModelManager, SimCLRVisualizer, SimCLRDataAugmentation

# Page configuration
st.set_page_config(
    page_title="SimCLR Visualization",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border: 2px solid transparent;
        transition: all 0.3s ease;
    }
    .feature-card:hover {
        border-color: #667eea;
        transform: translateY(-2px);
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #5a6fd8 0%, #6a4190 100%);
    }
    .similarity-score {
        font-size: 1.2em;
        font-weight: bold;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .high-similarity {
        background: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .medium-similarity {
        background: #fff3cd;
        color: #856404;
        border: 1px solid #ffeaa7;
    }
    .low-similarity {
        background: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)


class SimCLRApp:
    """SimCLR Application for visualization and analysis"""
    
    def __init__(self):
        """Initialize the application"""
        self.model_manager = SimCLRModelManager()
        self.visualizer = SimCLRVisualizer()
        self.data_augmentation = SimCLRDataAugmentation()
        
        # Initialize session state
        if 'model_created' not in st.session_state:
            st.session_state.model_created = False
        if 'images' not in st.session_state:
            st.session_state.images = []
        if 'embeddings' not in st.session_state:
            st.session_state.embeddings = None
        if 'projections' not in st.session_state:
            st.session_state.projections = None
        if 'similarity_matrix' not in st.session_state:
            st.session_state.similarity_matrix = None
        if 'training_history' not in st.session_state:
            st.session_state.training_history = {
                "loss": [],
                "accuracy": [],
                "learning_rate": []
            }
    
    def run(self):
        """Run the application"""
        self._display_header()
        self._display_sidebar()
        self._display_main_content()
    
    def _display_header(self):
        """Display the application header"""
        st.markdown("""
        <div class="main-header">
            <h1>🖼️ SimCLR Visualization</h1>
            <p>Simple Framework for Contrastive Learning of Visual Representations</p>
        </div>
        """, unsafe_allow_html=True)
    
    def _display_sidebar(self):
        """Display the sidebar with model configuration"""
        st.sidebar.title("🔧 設定")
        
        # Model configuration
        st.sidebar.subheader("🤖 モデル設定")
        
        # Encoder selection
        encoder_options = ["resnet18", "resnet50", "efficientnet_b0", "mobilenetv3_small"]
        selected_encoder = st.sidebar.selectbox(
            "エンコーダーを選択",
            encoder_options,
            index=0,
            help="SimCLRのエンコーダーバックボーンを選択してください"
        )
        
        # Projection dimension
        projection_dim = st.sidebar.slider(
            "投影次元",
            min_value=32,
            max_value=512,
            value=128,
            step=32,
            help="投影ヘッドの次元を設定してください"
        )
        
        # Temperature parameter
        temperature = st.sidebar.slider(
            "温度パラメータ",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            help="コントラスティブ損失の温度パラメータを設定してください"
        )
        
        # Create model button
        if st.sidebar.button("モデルを作成", type="primary"):
            with st.spinner("SimCLRモデルを作成中..."):
                # Update model manager configuration
                self.model_manager.model_name = selected_encoder
                self.model_manager.projection_dim = projection_dim
                self.model_manager.temperature = temperature
                
                # Create model
                success = self.model_manager.create_model()
                if success:
                    st.session_state.model_created = True
                    st.sidebar.success("✅ モデル作成完了")
                else:
                    st.sidebar.error("❌ モデル作成に失敗しました")
        
        # Model status
        if st.session_state.model_created:
            st.sidebar.success("✅ モデル作成済み")
            
            # Model info
            model_info = self.model_manager.get_model_info()
            st.sidebar.subheader("📊 モデル情報")
            st.sidebar.write(f"**エンコーダー:** {model_info['encoder']}")
            st.sidebar.write(f"**投影次元:** {model_info['projection_dim']}")
            st.sidebar.write(f"**温度:** {model_info['temperature']}")
            st.sidebar.write(f"**デバイス:** {model_info['device']}")
            st.sidebar.write(f"**パラメータ数:** {model_info['total_parameters']:,}")
        else:
            st.sidebar.warning("⚠️ モデルが作成されていません")
        
        # Image upload
        st.sidebar.subheader("🖼️ 画像アップロード")
        
        uploaded_files = st.sidebar.file_uploader(
            "画像ファイルをアップロード",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="複数の画像をアップロードできます"
        )
        
        if uploaded_files:
            st.session_state.images = []
            for uploaded_file in uploaded_files:
                image = Image.open(uploaded_file)
                st.session_state.images.append(image)
            
            st.sidebar.success(f"✅ {len(st.session_state.images)}枚の画像をアップロードしました")
            
            # Display sample images
            if st.session_state.images:
                st.sidebar.subheader("📸 アップロード画像")
                for i, image in enumerate(st.session_state.images[:3]):  # Show first 3
                    st.sidebar.image(image, caption=f"画像 {i+1}", use_column_width=True)
        
        # Sample data generation
        st.sidebar.subheader("🎲 サンプルデータ")
        
        if st.sidebar.button("サンプル画像を生成"):
            self._generate_sample_images()
    
    def _display_main_content(self):
        """Display the main content area"""
        if not st.session_state.model_created:
            st.warning("⚠️ まずサイドバーでSimCLRモデルを作成してください。")
            return
        
        # Create tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🖼️ 画像分析", 
            "🔍 埋め込み可視化", 
            "📊 類似度分析", 
            "📈 トレーニング履歴",
            "⚙️ デバッグ情報"
        ])
        
        with tab1:
            self._display_image_analysis_tab()
        
        with tab2:
            self._display_embedding_visualization_tab()
        
        with tab3:
            self._display_similarity_analysis_tab()
        
        with tab4:
            self._display_training_history_tab()
        
        with tab5:
            self._display_debug_tab()
    
    def _display_image_analysis_tab(self):
        """Display image analysis tab"""
        st.header("🖼️ 画像分析")
        
        if not st.session_state.images:
            st.warning("⚠️ 画像がアップロードされていません。サイドバーで画像をアップロードしてください。")
            return
        
        # Image preprocessing
        st.subheader("🔄 画像前処理")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**元画像**")
            # Display original images
            for i, image in enumerate(st.session_state.images[:6]):  # Show first 6
                st.image(image, caption=f"元画像 {i+1}", use_column_width=True)
        
        with col2:
            st.write("**データ拡張後**")
            # Display augmented images
            if st.button("データ拡張を実行"):
                with st.spinner("データ拡張を実行中..."):
                    augmented_images = []
                    for image in st.session_state.images[:6]:
                        augmented = self.data_augmentation(image)
                        # Convert back to PIL for display
                        augmented_pil = transforms.ToPILImage()(augmented)
                        augmented_images.append(augmented_pil)
                    
                    for i, aug_image in enumerate(augmented_images):
                        st.image(aug_image, caption=f"拡張画像 {i+1}", use_column_width=True)
        
        # Feature extraction
        st.subheader("🔍 特徴抽出")
        
        if st.button("特徴抽出を実行"):
            with st.spinner("特徴抽出を実行中..."):
                # Preprocess images
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
                
                processed_images = []
                for image in st.session_state.images:
                    processed = transform(image).unsqueeze(0)
                    processed_images.append(processed)
                
                # Concatenate all images
                batch = torch.cat(processed_images, dim=0)
                
                # Get embeddings and projections
                embeddings = self.model_manager.get_embeddings(batch)
                projections = self.model_manager.get_projections(batch)
                
                # Store results
                st.session_state.embeddings = embeddings.cpu().numpy()
                st.session_state.projections = projections.cpu().numpy()
                
                st.success(f"✅ 特徴抽出完了: {len(st.session_state.images)}枚の画像")
                
                # Display feature statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("埋め込み次元", embeddings.shape[1])
                with col2:
                    st.metric("投影次元", projections.shape[1])
                with col3:
                    st.metric("処理画像数", len(st.session_state.images))
    
    def _display_embedding_visualization_tab(self):
        """Display embedding visualization tab"""
        st.header("🔍 埋め込み可視化")
        
        if st.session_state.embeddings is None:
            st.warning("⚠️ 埋め込みが計算されていません。画像分析タブで特徴抽出を実行してください。")
            return
        
        # t-SNE visualization
        st.subheader("📊 t-SNE可視化")
        
        if st.button("t-SNE可視化を実行"):
            with st.spinner("t-SNE可視化を実行中..."):
                # Create random labels for demonstration
                labels = np.random.randint(0, 3, size=len(st.session_state.embeddings))
                
                # Plot embeddings
                fig = self.visualizer.plot_embeddings(
                    st.session_state.embeddings, 
                    labels,
                    "SimCLR埋め込みのt-SNE可視化"
                )
                
                if fig:
                    st.pyplot(fig)
                else:
                    st.error("t-SNE可視化に失敗しました。scikit-learnがインストールされているか確認してください。")
        
        # Embedding statistics
        st.subheader("📈 埋め込み統計")
        
        embeddings = st.session_state.embeddings
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("平均値", f"{np.mean(embeddings):.4f}")
        with col2:
            st.metric("標準偏差", f"{np.std(embeddings):.4f}")
        with col3:
            st.metric("最小値", f"{np.min(embeddings):.4f}")
        with col4:
            st.metric("最大値", f"{np.max(embeddings):.4f}")
        
        # Embedding distribution
        st.subheader("📊 埋め込み分布")
        
        # Create histogram
        fig = go.Figure()
        
        for i in range(min(5, embeddings.shape[1])):  # Show first 5 dimensions
            fig.add_trace(go.Histogram(
                x=embeddings[:, i],
                name=f'次元 {i+1}',
                opacity=0.7
            ))
        
        fig.update_layout(
            title="埋め込み次元の分布",
            xaxis_title="値",
            yaxis_title="頻度",
            barmode='overlay'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _display_similarity_analysis_tab(self):
        """Display similarity analysis tab"""
        st.header("📊 類似度分析")
        
        if st.session_state.projections is None:
            st.warning("⚠️ 投影が計算されていません。画像分析タブで特徴抽出を実行してください。")
            return
        
        # Compute similarity matrix
        st.subheader("🔍 類似度行列")
        
        if st.button("類似度行列を計算"):
            with st.spinner("類似度行列を計算中..."):
                projections = st.session_state.projections
                
                # Compute cosine similarity
                similarity_matrix = np.dot(projections, projections.T)
                
                # Store result
                st.session_state.similarity_matrix = similarity_matrix
                
                st.success("✅ 類似度行列の計算完了")
        
        # Display similarity matrix
        if st.session_state.similarity_matrix is not None:
            st.subheader("📈 類似度行列可視化")
            
            similarity_matrix = st.session_state.similarity_matrix
            
            # Create heatmap
            fig = go.Figure(data=go.Heatmap(
                z=similarity_matrix,
                colorscale='viridis',
                zmin=0,
                zmax=1
            ))
            
            fig.update_layout(
                title="コサイン類似度行列",
                xaxis_title="画像インデックス",
                yaxis_title="画像インデックス",
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Similarity statistics
            st.subheader("📊 類似度統計")
            
            # Remove diagonal elements for statistics
            mask = ~np.eye(similarity_matrix.shape[0], dtype=bool)
            off_diagonal = similarity_matrix[mask]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("平均類似度", f"{np.mean(off_diagonal):.4f}")
            with col2:
                st.metric("最大類似度", f"{np.max(off_diagonal):.4f}")
            with col3:
                st.metric("最小類似度", f"{np.min(off_diagonal):.4f}")
            with col4:
                st.metric("類似度標準偏差", f"{np.std(off_diagonal):.4f}")
            
            # Similarity distribution
            st.subheader("📊 類似度分布")
            
            fig = go.Figure(data=go.Histogram(
                x=off_diagonal,
                nbinsx=30,
                name="類似度分布"
            ))
            
            fig.update_layout(
                title="類似度の分布",
                xaxis_title="類似度",
                yaxis_title="頻度"
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def _display_training_history_tab(self):
        """Display training history tab"""
        st.header("📈 トレーニング履歴")
        
        # Simulate training history
        st.subheader("🎯 トレーニングシミュレーション")
        
        if st.button("トレーニング履歴を生成"):
            with st.spinner("トレーニング履歴を生成中..."):
                # Generate simulated training history
                epochs = 50
                loss = [2.0 * np.exp(-epoch/20) + 0.1 * np.random.random() for epoch in range(epochs)]
                accuracy = [0.3 + 0.6 * (1 - np.exp(-epoch/15)) + 0.05 * np.random.random() for epoch in range(epochs)]
                lr = [0.0003 * np.cos(epoch * np.pi / epochs) for epoch in range(epochs)]
                
                # Update training history
                st.session_state.training_history = {
                    "loss": loss,
                    "accuracy": accuracy,
                    "learning_rate": lr
                }
                
                st.success("✅ トレーニング履歴を生成しました")
        
        # Display training history
        if st.session_state.training_history["loss"]:
            st.subheader("📊 トレーニング曲線")
            
            # Create training history plot
            fig = self.visualizer.plot_training_history(st.session_state.training_history)
            
            if fig:
                st.pyplot(fig)
            
            # Training statistics
            st.subheader("📈 トレーニング統計")
            
            history = st.session_state.training_history
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("最終損失", f"{history['loss'][-1]:.4f}")
            with col2:
                st.metric("最終精度", f"{history['accuracy'][-1]:.4f}")
            with col3:
                st.metric("最小損失", f"{min(history['loss']):.4f}")
            with col4:
                st.metric("最大精度", f"{max(history['accuracy']):.4f}")
    
    def _display_debug_tab(self):
        """Display debug information tab"""
        st.header("⚙️ デバッグ情報")
        
        # Model information
        st.subheader("🤖 モデル情報")
        model_info = self.model_manager.get_model_info()
        st.json(model_info)
        
        # System information
        st.subheader("💻 システム情報")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**PyTorch情報:**")
            st.write(f"• PyTorch バージョン: {torch.__version__}")
            st.write(f"• CUDA 利用可能: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                st.write(f"• CUDA バージョン: {torch.version.cuda}")
                st.write(f"• GPU 数: {torch.cuda.device_count()}")
                st.write(f"• 現在のGPU: {torch.cuda.get_device_name()}")
        
        with col2:
            st.write("**アプリケーション情報:**")
            st.write(f"• モデル作成済み: {st.session_state.model_created}")
            st.write(f"• 画像数: {len(st.session_state.images)}")
            st.write(f"• 埋め込み計算済み: {st.session_state.embeddings is not None}")
            st.write(f"• 投影計算済み: {st.session_state.projections is not None}")
            st.write(f"• 類似度行列計算済み: {st.session_state.similarity_matrix is not None}")
        
        # Memory usage
        if torch.cuda.is_available():
            st.subheader("💾 GPUメモリ使用量")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                allocated = torch.cuda.memory_allocated() / 1024**3
                st.metric("割り当て済み", f"{allocated:.2f} GB")
            
            with col2:
                cached = torch.cuda.memory_reserved() / 1024**3
                st.metric("キャッシュ済み", f"{cached:.2f} GB")
            
            with col3:
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                st.metric("総メモリ", f"{total:.2f} GB")
        
        # Raw data
        if st.session_state.embeddings is not None:
            st.subheader("🔍 生データ")
            
            with st.expander("埋め込みデータ"):
                st.write(f"形状: {st.session_state.embeddings.shape}")
                st.dataframe(pd.DataFrame(st.session_state.embeddings))
        
        if st.session_state.similarity_matrix is not None:
            with st.expander("類似度行列"):
                st.write(f"形状: {st.session_state.similarity_matrix.shape}")
                st.dataframe(pd.DataFrame(st.session_state.similarity_matrix))
    
    def _generate_sample_images(self):
        """Generate sample images for demonstration"""
        st.sidebar.info("🎲 サンプル画像を生成中...")
        
        # Create simple colored rectangles as sample images
        sample_images = []
        colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange']
        
        for i, color in enumerate(colors):
            # Create a simple colored image
            img = Image.new('RGB', (224, 224), color)
            sample_images.append(img)
        
        st.session_state.images = sample_images
        st.sidebar.success(f"✅ {len(sample_images)}枚のサンプル画像を生成しました")


def main():
    """Main function"""
    app = SimCLRApp()
    app.run()


if __name__ == "__main__":
    main() 