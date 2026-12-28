import torch


def mask_tokens(
    input_ids: torch.Tensor,
    special_tokens_mask: torch.Tensor,
    vocab_size: int,
    mask_token_id: int,
    mlm_prob: float = 0.15,
    generator: torch.Generator | None = None,
):

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch_size, sequence_length).")

    if special_tokens_mask.shape != input_ids.shape:
        raise ValueError("special_tokens_mask must have the same shape as input_ids.")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    if not 0 <= mask_token_id < vocab_size:
        raise ValueError("mask_token_id must be within the vocabulary.")

    if not 0.0 <= mlm_prob <= 1.0:
        raise ValueError("mlm_prob must be between 0 and 1.")

    masked_input_ids = input_ids.clone()  # used to hide the selected token [MASK]
    labels = (
        input_ids.clone()
    )  # used to ignore every tokens except selected token [MASK]

    probability_matrix = torch.full(
        input_ids.shape,
        mlm_prob,
        device=input_ids.device,
    )

    probability_matrix.masked_fill_(special_tokens_mask.bool(), 0)
    masked_indices = torch.bernoulli(probability_matrix, generator=generator).bool()

    labels[~masked_indices] = (
        -100
    )  # Set to -100 because of cross entropy loss' default ignore indice

    # so we set every unselcted to -100 so cross entropy loss will ignore all except the mask token

    indices_replaced = (
        torch.bernoulli(
            torch.full(input_ids.shape, 0.8, device=input_ids.device),
            generator=generator,
        ).bool()
        & masked_indices  # 80 percent of the selected masked indicies will be replaced with mask , 10 percent will be replaced with random token and other 10 won't change
    )

    masked_input_ids[indices_replaced] = mask_token_id
    indices_random = (
        torch.bernoulli(
            torch.full(input_ids.shape, 0.5, device=input_ids.device),
            generator=generator,
        ).bool()
        & masked_indices
        & ~indices_replaced
    )
    random_words = torch.randint(
        low=0,
        high=vocab_size,
        size=input_ids.shape,
        dtype=input_ids.dtype,
        device=input_ids.device,
        generator=generator,
    )
    masked_input_ids[indices_random] = random_words[indices_random]

    return masked_input_ids, labels
