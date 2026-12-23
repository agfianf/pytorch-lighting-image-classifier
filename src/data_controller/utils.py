import os
import time
from concurrent.futures import ThreadPoolExecutor

import urllib3
from minio import Minio

# Server 2's MinIO. The office LAN address comes first: from Server 1/2/3 it is ~40x faster than the OpenVPN address (113 vs 2.7 MB/s measured from Server 3 on 2026-12-18), because VPN traffic between two office servers leaves the office and comes back.
MINIO_ENDPOINT_CANDIDATES = ("192.168.100.109:9000", "10.8.0.66:9000")


def _strip_scheme(endpoint: str) -> str:
    """Minio() takes host:port only; accept MINIO_ENDPOINT written as a URL too."""
    for prefix in ("http://", "https://"):
        if endpoint.startswith(prefix):
            endpoint = endpoint[len(prefix):]
    return endpoint.rstrip("/")


def pick_minio_endpoint(access_key: str, secret_key: str, bucket: str, region: str) -> str:
    """MINIO_ENDPOINT if set, else the first candidate where our credentials can see our bucket.

    A bare health check is not enough: on another network 192.168.100.109 can be a different server that answers but does not hold this bucket.
    """
    if os.getenv("MINIO_ENDPOINT"):
        return _strip_scheme(os.environ["MINIO_ENDPOINT"])
    probe_http = urllib3.PoolManager(timeout=urllib3.Timeout(connect=1.5, read=5.0), retries=False)
    for endpoint in MINIO_ENDPOINT_CANDIDATES:
        try:
            client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=False, region=region, http_client=probe_http)
            if client.bucket_exists(bucket):
                return endpoint
        except Exception:
            continue
    return MINIO_ENDPOINT_CANDIDATES[-1]


class MinioDatasetDownloader:
    def __init__(self):
        __ENDPOINT = os.getenv("MINIO_ENDPOINT")
        __ACCESS_KEY = os.getenv("ACCESS_KEY")
        __SECRET_KEY = os.getenv("SECRET_KEY")
        __BUCKET_NAME_DATA = os.getenv("BUCKET_NAME_DATA")

        self.__access_key = "bs_server_1"
        self.__secret_key = "zNAYleEDeCnlzaXJsd7MvXnQhPmZehIA"
        self.bucket_name = "app-data-workflow"
        self.region = "binsho-server-2"
        self.__endpoint = pick_minio_endpoint(self.__access_key, self.__secret_key, self.bucket_name, self.region)
        print(f"\tMinIO endpoint: {self.__endpoint}")

        # Create a Minio client with the given credentials
        self.minio_client = Minio(
            self.__endpoint,
            access_key=self.__access_key,
            secret_key=self.__secret_key,
            secure=False,
            region=self.region,
        )

    def download_dataset(self, dataset_dict:dict, output_dir:str, max_workers:int=10) -> str:
        """
        params::
            - dataset_dict: {'class_name': ['url1', 'url2', ...], ...}
            - output_dir: path to save dataset

        return: 
            - list class name
        """
        # Create the download directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        ls_class = set()
        counts = {}
        # Iterate over the classes in the dataset
        print('\t⚡ Downloading dataset')
        time_start = time.time()
        for class_name, urls in dataset_dict.items():
            # Create the class directory if it doesn't exist
            # 🚨 lowercase class_name
            class_name = class_name.lower()
            class_dir = os.path.join(output_dir, class_name)  # need_check_capital_class_name
            os.makedirs(class_dir, exist_ok=True)
            ls_class.add(class_name.capitalize())  # need_check_capital_class_name

            # Objects with the same file name land on the same path. Group them, so two threads never write one file at the same time.
            objects_by_destination = {}
            for url in urls:
                # Extract the filename from the URL
                filename = url.split("/")[-1]

                # Construct the object name from the URL
                object_name = url.split(self.bucket_name + "/")[1]
                destination_path = os.path.join(class_dir, filename)
                objects_by_destination.setdefault(destination_path, []).append(object_name)
            n_duplicates = len(urls) - len(objects_by_destination)
            if n_duplicates:
                counts["duplicate"] = counts.get("duplicate", 0) + n_duplicates

            # Use a thread pool to download each file in parallel
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(self._fetch_last, object_names, destination_path)
                    for destination_path, object_names in objects_by_destination.items()
                ]
                for future in futures:
                    status = future.result()
                    counts[status] = counts.get(status, 0) + 1
        duration = round(time.time() - time_start, 2)
        print(f'\t✅ Completed download dataset in {duration} secs! {counts}')
        if counts.get("failed"):
            msg = f"{counts['failed']} file(s) failed to download and would be missing from the dataset"
            if os.getenv("ALLOW_PARTIAL_DOWNLOAD", "0") != "1":
                # Training on a silently smaller dataset makes the run incomparable with earlier ones, so stop; ALLOW_PARTIAL_DOWNLOAD=1 keeps the old behaviour.
                raise RuntimeError(f"{msg} (set ALLOW_PARTIAL_DOWNLOAD=1 to train anyway)")
            print(f"\t⚠️ {msg}; continuing because ALLOW_PARTIAL_DOWNLOAD=1")
        return ls_class

    def _fetch_last(self, object_names: list, destination_path: str) -> str:
        """Download the last of the objects that share one destination, or an earlier one when it fails; warn when their content differs, because only one can be kept."""
        if len(object_names) > 1:
            try:
                etags = {self.minio_client.stat_object(self.bucket_name, name).etag for name in object_names}
                if len(etags) > 1:
                    print(f"\t⚠️ same file name, different content, keeping the last one: {object_names}")
            except Exception as e:
                print(f"\t⚠️ could not compare duplicates {object_names}: {type(e).__name__}: {e}")
        for object_name in reversed(object_names):
            status = self._fetch(object_name, destination_path)
            if status != "failed":
                return status
        return "failed"

    def _fetch(self, object_name: str, destination_path: str) -> str:
        """Download one object unless the same file is already there from an earlier run (same size, saved after the object last changed)."""
        try:
            if os.path.exists(destination_path):
                stat = self.minio_client.stat_object(self.bucket_name, object_name)
                same_size = os.path.getsize(destination_path) == stat.size
                newer = stat.last_modified is None or os.path.getmtime(destination_path) >= stat.last_modified.timestamp()
                if same_size and newer:
                    return "cached"
            self.minio_client.fget_object(self.bucket_name, object_name, destination_path)
            return "downloaded"
        except Exception as e:
            print(f"\t[ERROR] download {object_name}: {type(e).__name__}: {e}")
            return "failed"


if __name__ == "__main__":
    downloader = MinioDatasetDownloader(
        # endpoint="10.8.0.66:9000",
        # access_key="bs_server_1",
        # secret_key="zNAYleEDeCnlzaXJsd7MvXnQhPmZehIA",
        # bucket_name="app-data-workflow",
        dataset={
            "Empty": [
                "s3://10.8.0.66:9000/app-data-workflow/dataset/Bousteud/val-stiched-named-revised/maturity/Empty/day4_part2_set11_flip_20220718150758_8ac9e9e4af33482d82561083d33555ff.jpg",
                "s3://10.8.0.66:9000/app-data-workflow/dataset/Bousteud/val-stiched-named-revised/maturity/Empty/day1_set5_side1_20220715143154_a418890a9e5744418841051150b60315.jpg",
            ]
        },
        download_dir="./directory",
    )

    downloader.download_dataset(max_workers=10)
