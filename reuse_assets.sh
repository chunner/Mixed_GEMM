#!/bin/bash

# # check if assets from current pipeline already exist
# if [ -f assets_version ] && [ -d third_party/hf_assets ]; then
# 	echo Artifacts from this pipeline are used.
# 	exit 0
# fi

# download artifacts from prepare_hf_assets job
echo url: "http://8.152.206.202/aihuachun22/hf_assets/-/raw/main/hf_assets.zip?ref_type=heads&inline=false"

curl -fsSL "http://8.152.206.202/aihuachun22/hf_assets/-/raw/main/hf_assets.zip?ref_type=heads&inline=false" -o assets_artifacts.zip

if [ $? -ne 0 ]; then
	echo Artifact for job prepare_hf_assets not found. Please rerun prepare_hf_assets.
	exit 1
fi

unzip -o assets_artifacts.zip -d assets_artifacts

# if [ ! -f assets_version ]; then
# 	echo File assets_version does not exist. Artifact is invalid.
# 	exit 1
# fi

rm -rf third_party/hf_assets
mkdir -p third_party/hf_assets/models third_party/hf_assets/datasets

mv assets_artifacts/bert_base_sst2 third_party/hf_assets/models/
mv assets_artifacts/glue_sst2 third_party/hf_assets/datasets/


if [ ! -d third_party/hf_assets/models/bert_base_sst2 ] || [ ! -d third_party/hf_assets/datasets/glue_sst2 ]; then
	echo third_party/hf_assets content is incomplete.
	exit 1
fi

# ASSETS_VERSION=`cat assets_version`

# echo Reused assets version: $ASSETS_VERSION

# #!/bin/bash

# # check if assets from current pipeline already exist
# if [ -f assets_version ] && [ -d third_party/hf_assets ]; then
# 	echo Artifacts from this pipeline are used.
# 	exit 0
# fi

# # download artifacts from prepare_hf_assets job
# echo url: "$CI_API_V4_URL/projects/$CI_PROJECT_ID/jobs/artifacts/$CI_COMMIT_REF_NAME/download?job=prepare_hf_assets"

# curl -fsSL --output assets_artifacts.zip --header "JOB-TOKEN: $CI_JOB_TOKEN" \
# 	"$CI_API_V4_URL/projects/$CI_PROJECT_ID/jobs/artifacts/$CI_COMMIT_REF_NAME/download?job=prepare_hf_assets"

# if [ $? -ne 0 ]; then
# 	echo Artifact for job prepare_hf_assets not found. Please rerun prepare_hf_assets.
# 	exit 1
# fi

# unzip -o assets_artifacts.zip

# if [ ! -f assets_version ]; then
# 	echo File assets_version does not exist. Artifact is invalid.
# 	exit 1
# fi

# if [ ! -d third_party/hf_assets/models/bert_base_sst2 ] || [ ! -d third_party/hf_assets/datasets/glue_sst2 ]; then
# 	echo third_party/hf_assets content is incomplete.
# 	exit 1
# fi

# ASSETS_VERSION=`cat assets_version`

# echo Reused assets version: $ASSETS_VERSION
