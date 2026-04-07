class ServiceError(Exception):
    def __init__(
        self,
        provider: str,
        code: str,
        message: str,
        *,
        quota_exhausted: bool = False,
        retriable: bool = False,
        status_code: int | None = None,
        raw_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.message = message
        self.quota_exhausted = quota_exhausted
        self.retriable = retriable
        self.status_code = status_code
        self.raw_error = raw_error or message

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "code": self.code,
            "message": self.message,
            "quota_exhausted": self.quota_exhausted,
            "retriable": self.retriable,
            "status_code": self.status_code,
            "raw_error": self.raw_error,
        }
