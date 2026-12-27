"""Block reveal policy for single and batched requests."""
import math
import torch


def reveal(logits, canvas, step, *, greedy, generator, mask_id=151669,
           remasking_strategy="low_confidence_dynamic", dynamic_threshold=0.9):
    if remasking_strategy not in ["low_confidence_static", "low_confidence_dynamic"]: raise ValueError("Unknown remasking strategy")
    masked = canvas.eq(mask_id)
    values = logits[masked].float()
    if not torch.isfinite(values).all().item():
        raise RuntimeError('Non-finite diffusion logits')
    values[:, mask_id] = -torch.inf
    probabilities = values.softmax(-1)
    proposals = values.argmax(-1, keepdim=True) if greedy else torch.multinomial(probabilities, 1, generator=generator)
    confidence = probabilities.gather(1, proposals).squeeze(1)
    chosen = (confidence > dynamic_threshold if remasking_strategy == "low_confidence_dynamic"
              else torch.zeros_like(confidence, dtype=torch.bool))
    minimum = math.ceil(confidence.numel()/(5-step))
    if chosen.sum().item() < minimum:
        chosen[confidence.topk(minimum).indices] = True
    positions, tokens = masked.nonzero(as_tuple=True)[0][chosen], proposals.squeeze(1)[chosen]
    return positions, tokens


def reveal_batch(scores, canvases, step, *, greedy, generators, mask_id=151669,
                 scores_are_masked=False, remasking_strategy="low_confidence_dynamic", dynamic_threshold=0.9):
    """Keep four-token canvases on the host and collect batch decisions once.

    Each request retains its own generator and consumes the same number of
    multinomial rows as reveal(). The full logits stay on the device.
    """
    if remasking_strategy not in ['low_confidence_static','low_confidence_dynamic']: raise ValueError('Unknown remasking strategy')
    if not (len(scores)==len(canvases)==len(greedy)==len(generators)):
        raise ValueError('Reveal batch lengths differ')
    positions=[[i for i,token in enumerate(canvas) if token==mask_id] for canvas in canvases]
    counts=[len(p) for p in positions]
    if not counts or not all(counts):raise ValueError('Reveal requires pending masked positions')
    if scores_are_masked and any(len(score)!=count for score,count in zip(scores,counts,strict=True)):
        raise ValueError('Masked score count differs from the canvas')
    values=torch.cat([score if scores_are_masked else score[p]
                      for score,p in zip(scores,positions,strict=True)]).float()
    if not torch.isfinite(values).all().item():raise RuntimeError('Non-finite diffusion logits')
    values[:,mask_id]=-torch.inf
    probabilities=values.softmax(-1)
    proposals=[];start=0
    for count,g,rng in zip(counts,greedy,generators,strict=True):
        logits=values[start:start+count];probs=probabilities[start:start+count]
        proposed=logits.argmax(-1,keepdim=True) if g else torch.multinomial(probs,1,generator=rng)
        proposals.append(proposed.squeeze(1));start+=count
    tokens=torch.cat(proposals)
    minimums=[math.ceil(count/(5-step)) for count in counts]
    if all(minimum==count for minimum,count in zip(minimums,counts,strict=True)):
        # The last step (or a batch of single MASKs) must reveal every row.
        selected=torch.ones_like(tokens,dtype=torch.long)
    else:
        confidence=probabilities.gather(1,tokens[:,None]).squeeze(1)
        selected=(confidence>dynamic_threshold if remasking_strategy=='low_confidence_dynamic'
                  else torch.zeros_like(confidence,dtype=torch.bool));start=0
        # If >= minimum already pass the threshold, top-k is a subset of them.
        # Keep each request's top-k and RNG row order, sharing only pointwise work.
        for count,minimum in zip(counts,minimums,strict=True):
            if minimum==count:selected[start:start+count]=True
            else:selected[start:start+count][confidence[start:start+count].topk(minimum).indices]=True
            start+=count
        selected=selected.to(torch.long)
    packed=torch.cat((tokens,selected)).cpu().tolist()
    tokens,selected=packed[:len(tokens)],packed[len(tokens):]
    result=[];start=0
    for p,count in zip(positions,counts,strict=True):
        selection=[(pos,token) for pos,token,keep in zip(p,tokens[start:start+count],selected[start:start+count],strict=True) if keep]
        result.append(([p for p,_ in selection],[t for _,t in selection]));start+=count
    return result
