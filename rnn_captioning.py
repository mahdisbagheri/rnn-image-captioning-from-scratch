import math
from typing import Optional, Tuple
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.models import feature_extraction

def hello_rnn_captioning():
    print('Hello from rnn_captioning.py!')

class ImageEncoder(nn.Module):
    """Convolutional network that accepts images as input and outputs their spatial"""

    def __init__(self, pretrained: bool=True, verbose: bool=True):
        """
        Args:
            pretrained: Whether to initialize this model with pretrained weights
                from Torchvision library.
            verbose: Whether to log expected output shapes during instantiation.
        """
        super().__init__()
        self.cnn = torchvision.models.regnet_x_400mf(pretrained=pretrained)
        self.backbone = feature_extraction.create_feature_extractor(self.cnn, return_nodes={'trunk_output.block4': 'c5'})
        dummy_out = self.backbone(torch.randn(2, 3, 224, 224))['c5']
        self._out_channels = dummy_out.shape[1]
        if verbose:
            print('For input images in NCHW format, shape (2, 3, 224, 224)')
            print(f'Shape of output c5 features: {dummy_out.shape}')
        self.normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    @property
    def out_channels(self):
        """
        Number of output channels in extracted image features. You may access
        this value freely to define more modules to go with this encoder.
        """
        return self._out_channels

    def forward(self, images: torch.Tensor):
        if images.dtype == torch.uint8:
            images = images.to(dtype=self.cnn.stem[0].weight.dtype)
            images /= 255.0
        images = self.normalize(images)
        features = self.backbone(images)['c5']
        return features

def rnn_step_forward(x, prev_h, Wx, Wh, b):
    """Run the forward pass for a single timestep of a vanilla RNN that uses a tanh"""
    next_h, cache = (None, None)
    next_h = torch.tanh(x @ Wx + prev_h @ Wh + b)
    cache = (x, prev_h, Wx, Wh, next_h)
    return (next_h, cache)

def rnn_step_backward(dnext_h, cache):
    """Backward pass for a single timestep of a vanilla RNN."""
    dx, dprev_h, dWx, dWh, db = (None, None, None, None, None)
    x, prev_h, Wx, Wh, next_h = cache
    da = dnext_h * (1.0 - next_h ** 2)
    dx = da @ Wx.T
    dprev_h = da @ Wh.T
    dWx = x.T @ da
    dWh = prev_h.T @ da
    db = da.sum(dim=0)
    return (dx, dprev_h, dWx, dWh, db)

def rnn_forward(x, h0, Wx, Wh, b):
    """Run a vanilla RNN forward on an entire sequence of data. We assume an input"""
    h, cache = (None, None)
    N, T, D = x.shape
    prev_h = h0
    hidden_states = []
    step_caches = []
    for t in range(T):
        prev_h, step_cache = rnn_step_forward(x[:, t, :], prev_h, Wx, Wh, b)
        hidden_states.append(prev_h)
        step_caches.append(step_cache)
    h = torch.stack(hidden_states, dim=1)
    cache = step_caches
    return (h, cache)

def rnn_backward(dh, cache):
    """Compute the backward pass for a vanilla RNN over an entire sequence of data."""
    dx, dh0, dWx, dWh, db = (None, None, None, None, None)
    step_caches = cache
    T = len(step_caches)
    dx_steps = [None] * T
    dprev_h = torch.zeros_like(dh[:, 0, :])
    dWx = torch.zeros_like(step_caches[0][2])
    dWh = torch.zeros_like(step_caches[0][3])
    db = torch.zeros_like(step_caches[0][3][0])
    for t in range(T - 1, -1, -1):
        dx_t, dprev_h, dWx_t, dWh_t, db_t = rnn_step_backward(dh[:, t, :] + dprev_h, step_caches[t])
        dx_steps[t] = dx_t
        dWx = dWx + dWx_t
        dWh = dWh + dWh_t
        db = db + db_t
    dx = torch.stack(dx_steps, dim=1)
    dh0 = dprev_h
    return (dx, dh0, dWx, dWh, db)

class RNN(nn.Module):
    """
    Single-layer vanilla RNN module.

    You don't have to implement anything here but it is highly recommended to
    read through the code as you will implement subsequent modules.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        """Initialize an RNN. Model parameters to initialize:"""
        super().__init__()
        self.Wx = nn.Parameter(torch.randn(input_dim, hidden_dim).div(math.sqrt(input_dim)))
        self.Wh = nn.Parameter(torch.randn(hidden_dim, hidden_dim).div(math.sqrt(hidden_dim)))
        self.b = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x, h0):
        """
        Args:
            x: Input data for the entire timeseries, of shape (N, T, D)
            h0: Initial hidden state, of shape (N, H)

        Returns:
            hn: The hidden state output
        """
        hn, _ = rnn_forward(x, h0, self.Wx, self.Wh, self.b)
        return hn

    def step_forward(self, x, prev_h):
        """
        Args:
            x: Input data for one time step, of shape (N, D)
            prev_h: The previous hidden state, of shape (N, H)

        Returns:
            next_h: The next hidden state, of shape (N, H)
        """
        next_h, _ = rnn_step_forward(x, prev_h, self.Wx, self.Wh, self.b)
        return next_h

class WordEmbedding(nn.Module):
    """Simplified version of torch.nn.Embedding."""

    def __init__(self, vocab_size: int, embed_size: int):
        super().__init__()
        self.W_embed = nn.Parameter(torch.randn(vocab_size, embed_size).div(math.sqrt(vocab_size)))

    def forward(self, x):
        out = None
        out = self.W_embed[x]
        return out

def temporal_softmax_loss(x, y, ignore_index=None):
    """A temporal version of softmax loss for use in RNNs. We assume that we are"""
    loss = None
    loss = F.cross_entropy(x.reshape(-1, x.shape[-1]), y.reshape(-1), ignore_index=-100 if ignore_index is None else ignore_index, reduction='sum') / x.shape[0]
    return loss

class CaptioningRNN(nn.Module):
    """A CaptioningRNN produces captions from images using a recurrent"""

    def __init__(self, word_to_idx, input_dim: int=512, wordvec_dim: int=128, hidden_dim: int=128, cell_type: str='rnn', image_encoder_pretrained: bool=True, ignore_index: Optional[int]=None):
        """Construct a new CaptioningRNN instance."""
        super().__init__()
        if cell_type not in {'rnn', 'lstm', 'attn'}:
            raise ValueError('Invalid cell_type "%s"' % cell_type)
        self.cell_type = cell_type
        self.word_to_idx = word_to_idx
        self.idx_to_word = {i: w for w, i in word_to_idx.items()}
        vocab_size = len(word_to_idx)
        self._null = word_to_idx['<NULL>']
        self._start = word_to_idx.get('<START>', None)
        self._end = word_to_idx.get('<END>', None)
        self.ignore_index = ignore_index
        if self.cell_type != 'rnn':
            raise NotImplementedError('This assignment implements vanilla RNN captioning only.')
        self.image_encoder = ImageEncoder(pretrained=image_encoder_pretrained, verbose=False)
        self.feature_proj = nn.Linear(input_dim, hidden_dim)
        self.word_embed = WordEmbedding(vocab_size, wordvec_dim)
        self.rnn = RNN(wordvec_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, images, captions):
        """Compute training-time loss for the RNN. We input images and the GT"""
        captions_in = captions[:, :-1]
        captions_out = captions[:, 1:]
        loss = 0.0
        image_features = self.image_encoder(images)
        pooled_features = image_features.mean(dim=(2, 3))
        h0 = self.feature_proj(pooled_features)
        word_vectors = self.word_embed(captions_in)
        hidden_states = self.rnn(word_vectors, h0)
        scores = self.output_proj(hidden_states)
        loss = temporal_softmax_loss(scores, captions_out, ignore_index=self._null if self.ignore_index is None else self.ignore_index)
        return loss

    def sample(self, images, max_length=15):
        """Run a test-time forward pass for the model, sampling captions for input"""
        N = images.shape[0]
        captions = self._null * images.new(N, max_length).fill_(1).long()
        if self.cell_type == 'attn':
            attn_weights_all = images.new(N, max_length, 4, 4).fill_(0).float()
        with torch.no_grad():
            image_features = self.image_encoder(images)
            h = self.feature_proj(image_features.mean(dim=(2, 3)))
            current_words = torch.full((N,), self._start, dtype=torch.long, device=images.device)
            for t in range(max_length):
                word_vectors = self.word_embed(current_words)
                h = self.rnn.step_forward(word_vectors, h)
                scores = self.output_proj(h)
                current_words = scores.argmax(dim=1)
                captions[:, t] = current_words
        if self.cell_type == 'attn':
            return (captions, attn_weights_all.cpu())
        else:
            return captions

    def sample_topk(self, images, max_length=15, k=5, temperature=1.0):
        """Generate captions autoregressively using Top-k sampling."""
        captions = torch.full((images.shape[0], max_length), self._null, dtype=torch.long, device=images.device)
        if self.cell_type != 'rnn':
            raise NotImplementedError('Top-k sampling is defined for vanilla RNN captioning only.')
        if not isinstance(k, int) or isinstance(k, bool) or (not 1 <= k <= len(self.word_to_idx)):
            raise ValueError('k must be an integer between 1 and vocabulary size.')
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be a finite positive number.')
        with torch.no_grad():
            image_features = self.image_encoder(images)
            h = self.feature_proj(image_features.mean(dim=(2, 3)))
            current_words = torch.full((images.shape[0],), self._start, dtype=torch.long, device=images.device)
            for t in range(max_length):
                word_vectors = self.word_embed(current_words)
                h = self.rnn.step_forward(word_vectors, h)
                scores = self.output_proj(h)
                current_words = sample_from_logits_topk(scores, k=k, temperature=temperature)
                captions[:, t] = current_words
        return captions

def sample_from_logits_topk(logits, k=5, temperature=1.0):
    """Sample one token ID per row from temperature-scaled Top-k scores."""
    if logits.ndim != 2:
        raise ValueError('logits must have shape (N, V).')
    if not isinstance(k, int) or isinstance(k, bool) or (not 1 <= k <= logits.shape[1]):
        raise ValueError('k must be an integer between 1 and vocabulary size.')
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be a finite positive number.')
    if k == 1:
        return logits.argmax(dim=1)
    top_scores, top_ids = torch.topk(logits, k=k, dim=1)
    scaled_scores = (top_scores - top_scores.max(dim=1, keepdim=True).values) / temperature
    probabilities = torch.softmax(scaled_scores, dim=1)
    local_ids = torch.multinomial(probabilities, num_samples=1)
    return top_ids.gather(dim=1, index=local_ids).squeeze(1)

def central_difference_rnn_step(x, prev_h, Wx, Wh, b, dnext_h, eps=1e-05):
    """Numerically check one-step RNN gradients without autograd."""
    if eps <= 0:
        raise ValueError('eps must be positive.')
    inputs = [tensor.detach().clone().contiguous() for tensor in (x, prev_h, Wx, Wh, b)]
    fixed_upstream = dnext_h.detach()
    grad_names = ('dx', 'dprev_h', 'dWx', 'dWh', 'db')
    numerical_grads = {}
    for input_idx, (name, tensor) in enumerate(zip(grad_names, inputs)):
        grad = torch.empty_like(tensor)
        for entry_idx in range(tensor.numel()):
            positive_inputs = list(inputs)
            negative_inputs = list(inputs)
            positive_inputs[input_idx] = tensor.clone()
            negative_inputs[input_idx] = tensor.clone()
            positive_inputs[input_idx].reshape(-1)[entry_idx] += eps
            negative_inputs[input_idx].reshape(-1)[entry_idx] -= eps
            positive_loss = (rnn_step_forward(*positive_inputs)[0] * fixed_upstream).sum()
            negative_loss = (rnn_step_forward(*negative_inputs)[0] * fixed_upstream).sum()
            grad.reshape(-1)[entry_idx] = (positive_loss - negative_loss) / (2.0 * eps)
        numerical_grads[name] = grad
    return numerical_grads
