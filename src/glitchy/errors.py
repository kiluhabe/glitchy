class GlitchyError(Exception):
    exit_code = 1


class UsageError(GlitchyError):
    exit_code = 2


class DependencyError(GlitchyError):
    exit_code = 2


class RuntimeFailure(GlitchyError):
    exit_code = 1
