FROM public.ecr.aws/docker/library/busybox:1.36@sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662
COPY exp/optimize/model/rl/*.py /recipes/exp/optimize/model/rl/
COPY exp/optimize/model/rl/live/*.py /recipes/exp/optimize/model/rl/live/
COPY exp/common/traces/feedback.py /recipes/exp/common/traces/
COPY exp/common/sqlite/connection.py /recipes/exp/common/sqlite/
COPY exp/common/core/artifacts.py exp/common/core/files.py exp/common/core/host_scope.py exp/common/core/locks.py /recipes/exp/common/core/
ENTRYPOINT ["cp", "-R", "/recipes/exp", "/opt/recipes/"]
