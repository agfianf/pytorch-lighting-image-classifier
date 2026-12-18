import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from minio import Minio

# Server 2's MinIO. The office LAN address comes first: from Server 1/2/3 it is ~40x faster
# than the OpenVPN address (113 vs 2.7 MB/s measured from Server 3 on 2026-12-18), because
# VPN traffic between two office servers leaves the office and comes back.
MINIO_ENDPOINT_CANDIDATES = ("192.168.100.109:9000", "10.8.0.66:9000")


def pick_minio_endpoint() -> str:
    """MINIO_ENDPOINT if set, else the first candidate whose MinIO health check answers."""
    if os.getenv("MINIO_ENDPOINT"):
        return os.environ["MINIO_ENDPOINT"]
    for endpoint in MINIO_ENDPOINT_CANDIDATES:
        try:
            with urllib.request.urlopen(f"http://{endpoint}/minio/health/live", timeout=1.5) as r:
                if r.status == 200:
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

        self.__endpoint = pick_minio_endpoint()
        print(f"\tMinIO endpoint: {self.__endpoint}")
        self.__access_key = "bs_server_1"
        self.__secret_key = "zNAYleEDeCnlzaXJsd7MvXnQhPmZehIA"
        self.bucket_name = "app-data-workflow"
        self.region = "binsho-server-2"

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

            # Use a thread pool to download each file in parallel
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for url in urls:
                    # Extract the filename from the URL
                    filename = url.split("/")[-1]

                    # Construct the object name from the URL
                    object_name = url.split(self.bucket_name + "/")[1]

                    # Download the object to the class directory
                    destination_path = os.path.join(class_dir, filename)
                    futures.append(executor.submit(self._fetch, object_name, destination_path))
                for future in futures:
                    status = future.result()
                    counts[status] = counts.get(status, 0) + 1
        duration = round(time.time() - time_start, 2)
        print(f'\t✅ Completed download dataset in {duration} secs! {counts}')
        if counts.get("failed"):
            print(f"\t⚠️ {counts['failed']} file(s) failed to download and are missing from the dataset")
        return ls_class

    def _fetch(self, object_name: str, destination_path: str) -> str:
        """Download one object unless the same-size file is already there (a re-run)."""
        try:
            if os.path.exists(destination_path):
                size = self.minio_client.stat_object(self.bucket_name, object_name).size
                if os.path.getsize(destination_path) == size:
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
