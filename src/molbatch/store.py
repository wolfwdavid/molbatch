"""Object stores with the two write modes the pipeline needs.

put            - overwrite, used for small attempt markers.
put_if_absent  - create-only, used for shard outputs. A reader sees either no
                 object or the complete object, and a second writer never
                 replaces the first one's output.
"""
import os
import pathlib
import uuid


class LocalStore:
    """Directory-backed store with the same semantics, used by the unit tests."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.tmp = self.root / ".tmp"  # partial files live outside the key space
        self.tmp.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.root / "objects" / key

    def _write_tmp(self, data):
        tmp = self.tmp / uuid.uuid4().hex
        tmp.write_bytes(data)
        return tmp

    def exists(self, key):
        return self._path(key).is_file()

    def get(self, key):
        return self._path(key).read_bytes()

    def put(self, key, data):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self._write_tmp(data), path)

    def put_if_absent(self, key, data):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._write_tmp(data)
        try:
            os.link(tmp, path)  # atomic create-only: fails if the key already exists
            return True
        except FileExistsError:
            return False
        finally:
            tmp.unlink()

    def list(self, prefix=""):
        base = self.root / "objects"
        keys = (p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))


class S3Store:
    """S3-compatible store (MinIO in the cluster). A single PUT is atomic in S3;
    If-None-Match: * makes it create-only."""

    def __init__(self, endpoint, bucket, access_key, secret_key):
        import boto3

        self.bucket = bucket
        self.s3 = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1",
                               aws_access_key_id=access_key,
                               aws_secret_access_key=secret_key)

    def exists(self, key):
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key, data):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def put_if_absent(self, key, data):
        from botocore.exceptions import ClientError

        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, IfNoneMatch="*")
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "PreconditionFailed":
                return False
            raise

    def list(self, prefix=""):
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix)
        return sorted(o["Key"] for page in pages for o in page.get("Contents", []))
