# OpenTRM Documentation

Welcome to the OpenTRM documentation! OpenTRM is a compact multimodal model with recursive refinement designed for CPU-only embedded devices.

## Quick Links

- [Getting Started](getting_started.md) - Installation and first steps
- [Architecture](architecture.md) - Model architecture deep dive
- [API Reference](api_reference.md) - Complete API documentation
- [Deployment](deployment.md) - Embedded deployment guide
- [Training](training.md) - Training your own model

## Overview

OpenTRM (Open Tiny Recursion Model) is designed to run on resource-constrained devices like the Raspberry Pi 5. Key features:

- **Compact**: <10M parameters (typically 3-8M)
- **Multimodal**: Processes both images and text
- **Recursive**: Iterative refinement prevents hallucination
- **Efficient**: Optimized for CPU inference

## Minimum Requirements

| Component | Requirement |
|-----------|-------------|
| Python | 3.8+ |
| PyTorch | 1.9+ |
| RAM | 512MB+ |
| Storage | 50MB+ |

## License

MIT License - See [LICENSE](../LICENSE) for details.
