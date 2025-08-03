"""
SimCLR Model Manager
Handles SimCLR model loading, training, and inference for contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

try:
    import timm
except ImportError:
    print("Warning: timm library not found. Please install it for SimCLR functionality.")


class SimCLRModel(nn.Module):
    """SimCLR model implementation"""
    
    def __init__(self, encoder_name: str = "resnet18", projection_dim: int = 128, 
                 temperature: float = 0.5, feature_dim: int = 512):
        """Initialize SimCLR model
        
        Args:
            encoder_name: Name of the encoder backbone
            projection_dim: Dimension of the projection head
            temperature: Temperature parameter for contrastive loss
            feature_dim: Dimension of encoder features
        """
        super(SimCLRModel, self).__init__()
        
        self.encoder_name = encoder_name
        self.projection_dim = projection_dim
        self.temperature = temperature
        self.feature_dim = feature_dim
        
        # Encoder backbone
        if encoder_name == "resnet18":
            self.encoder = torchvision.models.resnet18(pretrained=False)
            # Remove the final classification layer
            self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
        elif encoder_name == "resnet50":
            self.encoder = torchvision.models.resnet50(pretrained=False)
            self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
        else:
            # Use timm models
            try:
                self.encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)
            except:
                raise ValueError(f"Unsupported encoder: {encoder_name}")
        
        # Projection head
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Features and projections
        """
        # Get features from encoder
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        
        # Get projections
        projections = self.projection_head(features)
        projections = F.normalize(projections, dim=1)
        
        return features, projections
    
    def contrastive_loss(self, projections: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute contrastive loss
        
        Args:
            projections: Projected features
            labels: Labels for positive pairs
            
        Returns:
            torch.Tensor: Contrastive loss
        """
        # Compute similarity matrix
        similarity_matrix = torch.matmul(projections, projections.T) / self.temperature
        
        # Create mask for positive pairs
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float()
        
        # Remove self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(projections.size(0)).view(1, -1),
            0
        )
        mask = mask * logits_mask
        
        # Compute log probabilities
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True))
        
        # Compute mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        
        # Loss
        loss = -mean_log_prob_pos.mean()
        
        return loss


class SimCLRDataAugmentation:
    """Data augmentation for SimCLR"""
    
    def __init__(self, image_size: int = 224, s: float = 1.0):
        """Initialize data augmentation
        
        Args:
            image_size: Size of input images
            s: Color jitter strength
        """
        self.image_size = image_size
        self.s = s
        
        # Color jitter
        color_jitter = transforms.ColorJitter(
            0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s
        )
        
        # Data augmentation pipeline
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(size=image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __call__(self, x):
        """Apply augmentation
        
        Args:
            x: Input image
            
        Returns:
            torch.Tensor: Augmented image
        """
        return self.transform(x)


class SimCLRModelManager:
    """SimCLR Model Manager for training and inference"""
    
    def __init__(self, model_name: str = "resnet18", projection_dim: int = 128,
                 temperature: float = 0.5, device: str = None):
        """Initialize SimCLR model manager
        
        Args:
            model_name: Name of the encoder backbone
            projection_dim: Dimension of the projection head
            temperature: Temperature parameter
            device: Device to use (cuda/cpu)
        """
        self.model_name = model_name
        self.projection_dim = projection_dim
        self.temperature = temperature
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.training_history = {
            "loss": [],
            "accuracy": [],
            "learning_rate": []
        }
        
        # Model configuration
        self.config = {
            "model_name": model_name,
            "projection_dim": projection_dim,
            "temperature": temperature,
            "device": self.device,
            "batch_size": 32,
            "learning_rate": 0.0003,
            "weight_decay": 1e-4,
            "epochs": 100,
            "image_size": 224
        }
    
    def create_model(self) -> bool:
        """Create SimCLR model
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            print(f"Creating SimCLR model with {self.model_name} encoder")
            
            # Determine feature dimension based on encoder
            if self.model_name == "resnet18":
                feature_dim = 512
            elif self.model_name == "resnet50":
                feature_dim = 2048
            else:
                # Default for other models
                feature_dim = 512
            
            # Create model
            self.model = SimCLRModel(
                encoder_name=self.model_name,
                projection_dim=self.projection_dim,
                temperature=self.temperature,
                feature_dim=feature_dim
            )
            
            # Move to device
            self.model.to(self.device)
            
            # Create optimizer
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config["learning_rate"],
                weight_decay=self.config["weight_decay"]
            )
            
            # Create scheduler
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config["epochs"]
            )
            
            print(f"SimCLR model created successfully on {self.device}")
            return True
            
        except Exception as e:
            print(f"Error creating SimCLR model: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information
        
        Returns:
            Dict[str, Any]: Model information
        """
        if self.model is None:
            return {"error": "Model not created"}
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            "model_name": self.model_name,
            "encoder": self.model_name,
            "projection_dim": self.projection_dim,
            "temperature": self.temperature,
            "device": self.device,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "config": self.config
        }
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """Get training history
        
        Returns:
            Dict[str, List[float]]: Training history
        """
        return self.training_history
    
    def save_model(self, path: str) -> bool:
        """Save model
        
        Args:
            path: Path to save model
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if self.model is None:
                return False
            
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
                'config': self.config,
                'training_history': self.training_history
            }, path)
            
            print(f"Model saved to {path}")
            return True
            
        except Exception as e:
            print(f"Error saving model: {str(e)}")
            return False
    
    def load_model(self, path: str) -> bool:
        """Load model
        
        Args:
            path: Path to load model from
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not torch.cuda.is_available():
                checkpoint = torch.load(path, map_location='cpu')
            else:
                checkpoint = torch.load(path)
            
            # Create model if not exists
            if self.model is None:
                self.create_model()
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer if exists
            if 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load config and history
            if 'config' in checkpoint:
                self.config.update(checkpoint['config'])
            
            if 'training_history' in checkpoint:
                self.training_history = checkpoint['training_history']
            
            print(f"Model loaded from {path}")
            return True
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False
    
    def get_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Get embeddings for images
        
        Args:
            images: Input images
            
        Returns:
            torch.Tensor: Embeddings
        """
        if self.model is None:
            raise ValueError("Model not created")
        
        self.model.eval()
        with torch.no_grad():
            features, _ = self.model(images.to(self.device))
        
        return features
    
    def get_projections(self, images: torch.Tensor) -> torch.Tensor:
        """Get projections for images
        
        Args:
            images: Input images
            
        Returns:
            torch.Tensor: Projections
        """
        if self.model is None:
            raise ValueError("Model not created")
        
        self.model.eval()
        with torch.no_grad():
            _, projections = self.model(images.to(self.device))
        
        return projections


class SimCLRVisualizer:
    """SimCLR visualization utilities"""
    
    def __init__(self):
        """Initialize visualizer"""
        self.colors = plt.cm.Set3(np.linspace(0, 1, 10))
    
    def plot_training_history(self, history: Dict[str, List[float]]) -> plt.Figure:
        """Plot training history
        
        Args:
            history: Training history
            
        Returns:
            plt.Figure: Training history plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        if 'loss' in history and history['loss']:
            axes[0, 0].plot(history['loss'])
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True)
        
        # Accuracy
        if 'accuracy' in history and history['accuracy']:
            axes[0, 1].plot(history['accuracy'])
            axes[0, 1].set_title('Training Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].grid(True)
        
        # Learning rate
        if 'learning_rate' in history and history['learning_rate']:
            axes[1, 0].plot(history['learning_rate'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True)
        
        # Loss vs Accuracy
        if ('loss' in history and history['loss'] and 
            'accuracy' in history and history['accuracy']):
            ax2 = axes[1, 1].twinx()
            line1 = axes[1, 1].plot(history['loss'], 'b-', label='Loss')
            line2 = ax2.plot(history['accuracy'], 'r-', label='Accuracy')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss', color='b')
            ax2.set_ylabel('Accuracy', color='r')
            axes[1, 1].set_title('Loss vs Accuracy')
            axes[1, 1].grid(True)
            
            # Legend
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            axes[1, 1].legend(lines, labels, loc='upper right')
        
        plt.tight_layout()
        return fig
    
    def plot_embeddings(self, embeddings: np.ndarray, labels: np.ndarray = None,
                       title: str = "SimCLR Embeddings") -> plt.Figure:
        """Plot embeddings using t-SNE
        
        Args:
            embeddings: Embeddings to plot
            labels: Labels for coloring
            title: Plot title
            
        Returns:
            plt.Figure: Embeddings plot
        """
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            print("scikit-learn not available for t-SNE")
            return None
        
        # Reduce dimensionality with t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if labels is not None:
            unique_labels = np.unique(labels)
            for i, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                          c=[self.colors[i % len(self.colors)]], 
                          label=f'Class {label}', alpha=0.7)
            ax.legend()
        else:
            ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7)
        
        ax.set_title(title)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_similarity_matrix(self, similarity_matrix: np.ndarray, 
                              title: str = "Similarity Matrix") -> plt.Figure:
        """Plot similarity matrix
        
        Args:
            similarity_matrix: Similarity matrix
            title: Plot title
            
        Returns:
            plt.Figure: Similarity matrix plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(similarity_matrix, cmap='viridis', aspect='auto')
        ax.set_title(title)
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Sample Index')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Similarity')
        
        return fig 