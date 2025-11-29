import torch

def main():
    print("PyTorch version:", torch.__version__)
    print("Is CUDA available?", torch.cuda.is_available())

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using device:", torch.cuda.get_device_name(device))

        # Simple operation on GPU
        a = torch.rand(1000, 1000, device=device)
        b = torch.rand(1000, 1000, device=device)
        c = torch.matmul(a, b)
        print("Matrix multiplication result (sum):", c.sum().item())
    else:
        print("No GPU available.")

if __name__ == "__main__":
    main()