"""Retry transport/worker loss; stop immediately on computation or identity failures."""


def may_retry(error, attempt, maximum_retries):
    if attempt>=maximum_retries:return False
    cause=getattr(error,'cause',None) or error
    return (isinstance(cause,(TimeoutError,ConnectionError))
            or type(cause).__name__ in ['ActorDiedError','WorkerCrashedError','GetTimeoutError'])
