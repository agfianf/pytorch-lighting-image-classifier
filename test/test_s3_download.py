import threading
from types import SimpleNamespace
from unittest import mock

from src.data_controller.downloader import sub_s3_directory_ds
from src.data_controller.utils import MinioDatasetDownloader

BUCKET = "app-data-workflow"
OBJECTS = [
    f"s3://host:9000/{BUCKET}/data/foo/Yes/a.jpg",
    f"s3://host:9000/{BUCKET}/data/foo-8/Yes/b.jpg",
]


def test_folder_does_not_match_sibling_with_same_prefix():
    def fake_list(url, return_full_path):
        return [o for o in OBJECTS if o.startswith(url)]

    with mock.patch.object(sub_s3_directory_ds.StorageManager, "list", side_effect=fake_list):
        for url in (f"s3://host:9000/{BUCKET}/data/foo", f"s3://host:9000/{BUCKET}/data/foo/"):
            result = sub_s3_directory_ds.S3DirectoryDownloader.extract_dict_format_from_s3_url(url)
            assert dict(result) == {"yes": [OBJECTS[0]]}


class FakeMinio:
    def __init__(self, etags):
        self.etags = etags
        self.fetched = []
        self.lock = threading.Lock()

    def stat_object(self, bucket, name):
        return SimpleNamespace(etag=self.etags[name], size=1, last_modified=None)

    def fget_object(self, bucket, name, path):
        with self.lock:
            self.fetched.append(name)
        with open(path, "w") as f:
            f.write("x")


def _download(tmp_path, etags):
    downloader = MinioDatasetDownloader.__new__(MinioDatasetDownloader)
    downloader.bucket_name = BUCKET
    downloader.minio_client = FakeMinio(etags)
    urls = [f"s3://host:9000/{BUCKET}/{name}" for name in etags]
    downloader.download_dataset({"Yes": urls}, str(tmp_path))
    return downloader.minio_client.fetched


def test_same_file_name_is_downloaded_once(tmp_path, capsys):
    fetched = _download(tmp_path, {"x/Yes/a.jpg": "1", "y/Yes/a.jpg": "1", "y/Yes/b.jpg": "2"})
    assert sorted(fetched) == ["y/Yes/a.jpg", "y/Yes/b.jpg"]
    assert sorted(p.name for p in (tmp_path / "yes").iterdir()) == ["a.jpg", "b.jpg"]
    assert "different content" not in capsys.readouterr().out


def test_same_file_name_with_different_content_warns(tmp_path, capsys):
    _download(tmp_path, {"x/Yes/a.jpg": "1", "y/Yes/a.jpg": "2"})
    assert "different content" in capsys.readouterr().out
